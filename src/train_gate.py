"""Adaptive gate: learned per-instance fusion of SASGCN + SASRec scores.

Loads frozen SASGCN and SASRec checkpoints, trains a tiny gate network
to blend their standardized scores using per-instance features.
Initialized at a known-good fixed lambda so it starts at the oracle blend.

Gate equation:
    lambda_ui = sigma(logit(base_lambda) + f_theta(features))
    y_hat     = g_std + lambda_ui * (s_std - g_std)

Features (4-dim): [g_std, s_std, log(1+item_pop), log(1+user_len)]
Network: Linear(4,16) -> ReLU -> Linear(16,1), last layer zero-initialized.

Usage:
    python -I src/train_gate.py \\
        --data roadmap/data/amazon-book/amazon_book.pkl \\
        --checkpoint-dir results/book/seed_42/checkpoints \\
        --seed 42 --ranking sampled
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from run_beauty import (
    DEVICE,
    JointHybrid,
    SASRec,
    build_graph,
    evaluation_users,
    known_items,
    pad_sequence,
    sampled_candidates,
    set_seed,
)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class AdaptiveGate(nn.Module):
    def __init__(self, base_lambda=0.25, hidden_dim=16):
        super().__init__()
        self.base_logit = math.log(base_lambda / (1 - base_lambda))
        self.net = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features):
        """features: (..., 4) -> (blended_score, lambda)"""
        adj = self.net(features).squeeze(-1)
        lam = torch.sigmoid(self.base_logit + adj)
        g = features[..., 0]
        s = features[..., 1]
        return g + lam * (s - g), lam


# ---------------------------------------------------------------------------
# Score precomputation
# ---------------------------------------------------------------------------

def compute_item_popularity(data):
    pop = Counter()
    for items in data["train"].values():
        for item in items:
            pop[item] += 1
    return pop


def _score_model(model, user_t, items_t, seq_t, len_t, propagated=None):
    """Score items with any model type, handling LightGCN's different API."""
    from run_beauty import LightGCN
    if isinstance(model, LightGCN):
        return model.score(user_t, items_t, propagated=propagated)
    return model.score(user_t, items_t, seq_t, len_t)


def precompute_scores(sasgcn, expert, data, args, split):
    """Score every user's candidates with both frozen experts."""
    from run_beauty import LightGCN
    candidate_seed = args.seed + (10_000 if split == "validation" else 20_000)
    users = evaluation_users(data, args.max_eval_users, candidate_seed)
    all_known = known_items(data)
    item_pop = compute_item_popularity(data)

    sasgcn.eval()
    expert.eval()
    sasgcn.cache_graph()
    if hasattr(expert, "cache_graph"):
        expert.cache_graph()

    expert_prop = None
    if isinstance(expert, LightGCN):
        with torch.no_grad():
            expert_prop = expert.propagate()

    records = {}
    with torch.no_grad():
        for i, user in enumerate(users):
            positive = data[split][user][0]
            if args.ranking == "full":
                candidates = [positive] + [
                    item for item in range(data["num_items"])
                    if item not in all_known[user]
                ]
            else:
                candidates = sampled_candidates(
                    user, positive, all_known[user],
                    data["num_items"], args.num_negatives, candidate_seed,
                )

            if split == "validation":
                history = data["train"][user]
            else:
                history = data["train"][user] + data["validation"][user]
            padded, length = pad_sequence(history, args.max_seq_len)

            user_t = torch.tensor([user], device=DEVICE)
            items_t = torch.tensor(candidates, device=DEVICE)
            seq_t = torch.tensor([padded], device=DEVICE)
            len_t = torch.tensor([length], device=DEVICE)

            g_raw = sasgcn.score(user_t, items_t, seq_t, len_t).cpu()
            s_raw = _score_model(expert, user_t, items_t, seq_t, len_t,
                                 propagated=expert_prop).cpu()

            g_std = (g_raw - g_raw.mean()) / g_raw.std().clamp(min=1e-8)
            s_std = (s_raw - s_raw.mean()) / s_raw.std().clamp(min=1e-8)

            pops = torch.tensor(
                [math.log(1 + item_pop.get(c, 0)) for c in candidates]
            )
            user_len = math.log(1 + len(data["train"][user]))

            records[user] = {
                "g_std": g_std,
                "s_std": s_std,
                "pops": pops,
                "user_len": user_len,
                "num_train": len(data["train"][user]),
            }

            if (i + 1) % 5000 == 0:
                log(f"  scored {i+1}/{len(users)} users ({split})")

    sasgcn.clear_graph()
    if hasattr(expert, "clear_graph"):
        expert.clear_graph()
    return records


# ---------------------------------------------------------------------------
# Dataset building
# ---------------------------------------------------------------------------

def build_bpr_dataset(records, neg_per_pos=None):
    """Build (pos_features, neg_features) tensors for BPR training.

    If neg_per_pos is set, subsample that many negatives per user.
    """
    pos_list = []
    neg_list = []

    for rec in records.values():
        g, s, pops = rec["g_std"], rec["s_std"], rec["pops"]
        ulen = rec["user_len"]
        num_neg = len(g) - 1

        if neg_per_pos is not None and neg_per_pos < num_neg:
            indices = random.sample(range(1, len(g)), neg_per_pos)
        else:
            indices = range(1, len(g))

        pos_feat = torch.tensor([g[0].item(), s[0].item(), pops[0].item(), ulen])
        for j in indices:
            neg_feat = torch.tensor([g[j].item(), s[j].item(), pops[j].item(), ulen])
            pos_list.append(pos_feat)
            neg_list.append(neg_feat)

    return torch.stack(pos_list), torch.stack(neg_list)


# ---------------------------------------------------------------------------
# Lambda sweep (baseline)
# ---------------------------------------------------------------------------

def fixed_lambda_eval(records, lam, k=10):
    ndcg_list = []
    for rec in records.values():
        g, s = rec["g_std"], rec["s_std"]
        blended = (1 - lam) * g + lam * s
        order = torch.argsort(blended, descending=True).tolist()
        rank = order.index(0) + 1
        ndcg_list.append(1.0 / math.log2(rank + 1) if rank <= k else 0.0)
    return float(np.mean(ndcg_list))


def sweep_base_lambda(records, k=10):
    best_lam, best_ndcg = 0.0, -1.0
    log("sweeping fixed lambda to find base_lambda")
    for lam in np.arange(0, 0.55, 0.05):
        ndcg = fixed_lambda_eval(records, lam, k)
        marker = ""
        if ndcg > best_ndcg:
            best_ndcg = ndcg
            best_lam = round(float(lam), 2)
            marker = " <-"
        log(f"  lambda={lam:.2f} -> NDCG@{k}={ndcg:.4f}{marker}")
    return best_lam, best_ndcg


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_gate(gate, train_records, val_records, args):
    pos_feats, neg_feats = build_bpr_dataset(train_records, neg_per_pos=19)
    dataset = TensorDataset(pos_feats, neg_feats)
    loader = DataLoader(dataset, batch_size=args.gate_batch_size, shuffle=True)
    optimizer = torch.optim.Adam(gate.parameters(), lr=args.gate_lr)

    best_score = -1.0
    best_state = None
    stale = 0

    log(f"gate training: {len(dataset)} pairs, {len(loader)} batches/epoch")

    for epoch in range(1, args.gate_epochs + 1):
        gate.train()
        total_loss = 0.0
        for pos_batch, neg_batch in loader:
            pos_batch = pos_batch.to(DEVICE)
            neg_batch = neg_batch.to(DEVICE)
            pos_score, _ = gate(pos_batch)
            neg_score, _ = gate(neg_batch)
            loss = -torch.log(torch.sigmoid(pos_score - neg_score) + 1e-10).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * pos_batch.size(0)

        if epoch % args.gate_eval_every != 0:
            continue

        val_ndcg = evaluate_gate(gate, val_records)
        avg_loss = total_loss / len(dataset)
        log(f"  epoch {epoch:3d}: loss={avg_loss:.5f}, val NDCG@10={val_ndcg:.4f}")

        if val_ndcg > best_score:
            best_score = val_ndcg
            best_state = {k: v.cpu().clone() for k, v in gate.state_dict().items()}
            stale = 0
        else:
            stale += args.gate_eval_every
            if stale >= args.gate_patience:
                log(f"  early stopped at epoch {epoch} (best val={best_score:.4f})")
                break

    if best_state is not None:
        gate.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    return best_score


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_gate(gate, records, k=10):
    gate.eval()
    ndcg_list = []
    with torch.no_grad():
        for rec in records.values():
            g, s, pops = rec["g_std"], rec["s_std"], rec["pops"]
            ulen = rec["user_len"]
            user_lens = torch.full((len(g),), ulen)
            features = torch.stack([g, s, pops, user_lens], dim=-1).to(DEVICE)
            scores, _ = gate(features)
            order = torch.argsort(scores, descending=True).cpu().tolist()
            rank = order.index(0) + 1
            ndcg_list.append(1.0 / math.log2(rank + 1) if rank <= k else 0.0)
    return float(np.mean(ndcg_list))


def full_evaluate_gate(gate, records):
    gate.eval()
    per_user = {}
    lambdas_all = []

    with torch.no_grad():
        for user, rec in records.items():
            g, s, pops = rec["g_std"], rec["s_std"], rec["pops"]
            ulen = rec["user_len"]
            user_lens = torch.full((len(g),), ulen)
            features = torch.stack([g, s, pops, user_lens], dim=-1).to(DEVICE)
            scores, lam = gate(features)
            lambdas_all.append(lam.cpu())

            order = torch.argsort(scores, descending=True).cpu().tolist()
            rank = order.index(0) + 1
            row = {}
            for k in (10, 20):
                row[f"Recall@{k}"] = float(rank <= k)
                row[f"NDCG@{k}"] = 1.0 / math.log2(rank + 1) if rank <= k else 0.0
            row["lambda_mean"] = float(lam.mean())
            row["lambda_std"] = float(lam.std())
            row["num_train"] = rec["num_train"]
            per_user[user] = row

    metrics = {}
    for key in ("NDCG@10", "NDCG@20", "Recall@10", "Recall@20"):
        metrics[key] = float(np.mean([r[key] for r in per_user.values()]))

    all_lam = torch.cat(lambdas_all)
    metrics["lambda_mean"] = float(all_lam.mean())
    metrics["lambda_std"] = float(all_lam.std())
    metrics["lambda_min"] = float(all_lam.min())
    metrics["lambda_max"] = float(all_lam.max())

    return metrics, per_user


# ---------------------------------------------------------------------------
# Analysis by user activity and item popularity
# ---------------------------------------------------------------------------

def analyze_by_quartile(per_user, key="num_train"):
    """Split users by activity level and report metrics per group."""
    users = list(per_user.keys())
    vals = [per_user[u][key] for u in users]
    q25, q50, q75 = np.percentile(vals, [25, 50, 75])

    buckets = {
        f"Q1 (≤{int(q25)})": [],
        f"Q2 ({int(q25)+1}-{int(q50)})": [],
        f"Q3 ({int(q50)+1}-{int(q75)})": [],
        f"Q4 (>{int(q75)})": [],
    }
    thresholds = [q25, q50, q75, float("inf")]
    names = list(buckets.keys())

    for u in users:
        v = per_user[u][key]
        for i, t in enumerate(thresholds):
            if v <= t:
                buckets[names[i]].append(u)
                break

    results = {}
    for name, user_list in buckets.items():
        if not user_list:
            continue
        ndcg = np.mean([per_user[u]["NDCG@10"] for u in user_list])
        recall = np.mean([per_user[u]["Recall@10"] for u in user_list])
        lam = np.mean([per_user[u]["lambda_mean"] for u in user_list])
        results[name] = {
            "num_users": len(user_list),
            "NDCG@10": float(ndcg),
            "Recall@10": float(recall),
            "lambda_mean": float(lam),
        }
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--checkpoint-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--embedding-dim", type=int, default=64)
    p.add_argument("--max-seq-len", type=int, default=50)
    p.add_argument("--num-negatives", type=int, default=99)
    p.add_argument("--ranking", choices=("full", "sampled"), default="sampled")
    p.add_argument("--max-eval-users", type=int, default=None)
    p.add_argument("--expert", choices=("sasrec", "lightgcn", "sasgcn_alt"),
                    default="sasrec",
                    help="Second expert to blend with SASGCN. "
                         "'sasgcn_alt' loads a 2nd SASGCN from --expert-dir.")
    p.add_argument("--expert-dir", type=Path, default=None,
                    help="Checkpoint dir for sasgcn_alt (different seed).")
    # Gate-specific
    p.add_argument("--base-lambda", type=float, default=None,
                    help="Starting expert weight. If None, found by sweep.")
    p.add_argument("--gate-hidden", type=int, default=16)
    p.add_argument("--gate-lr", type=float, default=1e-3)
    p.add_argument("--gate-epochs", type=int, default=200)
    p.add_argument("--gate-eval-every", type=int, default=5)
    p.add_argument("--gate-patience", type=int, default=30)
    p.add_argument("--gate-batch-size", type=int, default=4096)
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    log("loading data")
    with args.data.open("rb") as f:
        data = pickle.load(f)
    log(f"users={data['num_users']}, items={data['num_items']}")

    adjacency = build_graph(data["train"], data["num_users"], data["num_items"])
    load_kwargs = {"map_location": DEVICE}
    if hasattr(torch.serialization, "add_safe_globals"):
        load_kwargs["weights_only"] = True

    log("loading SASGCN checkpoint (base expert)")
    sasgcn = JointHybrid(
        data["num_users"], data["num_items"], args.embedding_dim, args.max_seq_len,
        adjacency, graph_kind="gcn", fusion_kind="concat", graph_layers=2, seq_layers=2,
    ).to(DEVICE)
    sasgcn.load_state_dict(torch.load(args.checkpoint_dir / "sasgcn.pt", **load_kwargs))

    if args.expert == "sasrec":
        log("loading SASRec checkpoint (second expert)")
        expert = SASRec(data["num_items"], args.embedding_dim, args.max_seq_len).to(DEVICE)
        expert.load_state_dict(torch.load(args.checkpoint_dir / "sasrec.pt", **load_kwargs))
        expert_name = "sasrec"
    elif args.expert == "lightgcn":
        from run_beauty import LightGCN
        log("loading LightGCN checkpoint (second expert)")
        expert = LightGCN(data["num_users"], data["num_items"], args.embedding_dim,
                          adjacency).to(DEVICE)
        expert.load_state_dict(torch.load(args.checkpoint_dir / "lightgcn.pt", **load_kwargs))
        expert_name = "lightgcn"
    elif args.expert == "sasgcn_alt":
        if args.expert_dir is None:
            raise ValueError("--expert-dir required for sasgcn_alt")
        log(f"loading SASGCN-alt from {args.expert_dir} (diversity control)")
        expert = JointHybrid(
            data["num_users"], data["num_items"], args.embedding_dim, args.max_seq_len,
            adjacency, graph_kind="gcn", fusion_kind="concat", graph_layers=2, seq_layers=2,
        ).to(DEVICE)
        expert.load_state_dict(torch.load(args.expert_dir / "sasgcn.pt", **load_kwargs))
        expert_name = "sasgcn_alt"

    # --- Precompute scores on both splits ---
    log(f"precomputing scores: SASGCN + {expert_name} (validation)")
    val_records = precompute_scores(sasgcn, expert, data, args, "validation")
    log(f"  {len(val_records)} users scored")

    log(f"precomputing scores: SASGCN + {expert_name} (test)")
    test_records = precompute_scores(sasgcn, expert, data, args, "test")
    log(f"  {len(test_records)} users scored")

    # --- Find base lambda ---
    if args.base_lambda is not None:
        base_lambda = args.base_lambda
        val_fixed = fixed_lambda_eval(val_records, base_lambda)
        log(f"using provided base_lambda={base_lambda}, val NDCG@10={val_fixed:.4f}")
    else:
        base_lambda, val_fixed = sweep_base_lambda(val_records)
        log(f"best base_lambda={base_lambda}, val NDCG@10={val_fixed:.4f}")

    test_fixed = fixed_lambda_eval(test_records, base_lambda)
    log(f"fixed lambda={base_lambda} test NDCG@10={test_fixed:.4f}")

    # --- Train gate ---
    log(f"training adaptive gate (hidden={args.gate_hidden}, base_lambda={base_lambda})")
    gate = AdaptiveGate(base_lambda=base_lambda, hidden_dim=args.gate_hidden).to(DEVICE)
    log(f"gate params: {sum(p.numel() for p in gate.parameters())}")

    best_val = train_gate(gate, val_records, val_records, args)

    # --- Evaluate on test ---
    log("evaluating gate on test split")
    test_metrics, test_per_user = full_evaluate_gate(gate, test_records)
    log(f"gate test: NDCG@10={test_metrics['NDCG@10']:.4f}, "
        f"NDCG@20={test_metrics['NDCG@20']:.4f}, "
        f"Recall@10={test_metrics['Recall@10']:.4f}")
    log(f"gate lambda stats: mean={test_metrics['lambda_mean']:.4f}, "
        f"std={test_metrics['lambda_std']:.4f}, "
        f"range=[{test_metrics['lambda_min']:.4f}, {test_metrics['lambda_max']:.4f}]")

    # --- Fixed-lambda baselines on test ---
    log("fixed-lambda baselines on test:")
    baselines = {}
    for lam in [0, 0.10, 0.15, 0.20, 0.25, 0.30, 0.50, 1.0]:
        ndcg = fixed_lambda_eval(test_records, lam)
        baselines[f"{lam:.2f}"] = ndcg
        log(f"  lambda={lam:.2f} -> test NDCG@10={ndcg:.4f}")

    # --- Standalone model baselines on test ---
    log("standalone baselines on test:")
    sasgcn_ndcg = fixed_lambda_eval(test_records, 0.0)
    expert_ndcg = fixed_lambda_eval(test_records, 1.0)
    log(f"  SASGCN (lambda=0): {sasgcn_ndcg:.4f}")
    log(f"  {expert_name} (lambda=1): {expert_ndcg:.4f}")

    # --- Analysis by user activity ---
    log("analysis by user activity quartile:")
    by_activity = analyze_by_quartile(test_per_user, "num_train")
    for name, stats in by_activity.items():
        log(f"  {name}: {stats['num_users']} users, "
            f"NDCG@10={stats['NDCG@10']:.4f}, "
            f"lambda={stats['lambda_mean']:.4f}")

    # --- Summary table ---
    print("\n" + "=" * 70)
    print("ADAPTIVE GATE — RESULTS SUMMARY")
    print("=" * 70)
    print(f"Base lambda (from sweep): {base_lambda}")
    print(f"Gate parameters: {sum(p.numel() for p in gate.parameters())}")
    print()
    print(f"{'Model':<30} {'Test NDCG@10':>12} {'Test NDCG@20':>12} {'Recall@10':>12}")
    print("-" * 70)
    print(f"{'SASGCN (standalone)':<30} {sasgcn_ndcg:>12.4f}")
    print(f"{expert_name + ' (standalone)':<30} {expert_ndcg:>12.4f}")
    print(f"{'Fixed blend (lambda=' + str(base_lambda) + ')':<30} {test_fixed:>12.4f}")
    print(f"{'Adaptive gate':<30} {test_metrics['NDCG@10']:>12.4f} "
          f"{test_metrics['NDCG@20']:>12.4f} {test_metrics['Recall@10']:>12.4f}")
    delta = test_metrics["NDCG@10"] - test_fixed
    pct = 100 * delta / test_fixed if test_fixed > 0 else 0
    print(f"\nGate vs fixed blend: {delta:+.4f} ({pct:+.2f}%)")
    delta2 = test_metrics["NDCG@10"] - sasgcn_ndcg
    pct2 = 100 * delta2 / sasgcn_ndcg if sasgcn_ndcg > 0 else 0
    print(f"Gate vs SASGCN:      {delta2:+.4f} ({pct2:+.2f}%)")

    print("\n" + "=" * 70)
    print("LAMBDA DISTRIBUTION BY USER ACTIVITY")
    print("=" * 70)
    for name, stats in by_activity.items():
        bar = "#" * int(stats["lambda_mean"] * 40)
        print(f"  {name:<20} lambda={stats['lambda_mean']:.4f} "
              f"NDCG@10={stats['NDCG@10']:.4f}  {bar}")

    # --- Save ---
    suffix = f"_gate_{expert_name}"
    output = args.output or (args.checkpoint_dir.parent / f"adaptive{suffix}.json")
    payload = {
        "expert": expert_name,
        "base_lambda": base_lambda,
        "gate_params": sum(p.numel() for p in gate.parameters()),
        "val_best_ndcg10": best_val,
        "test_metrics": test_metrics,
        "test_fixed_blend": test_fixed,
        "test_baselines": baselines,
        "by_activity": by_activity,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as f:
        json.dump(payload, f, indent=2)

    ckpt_path = args.checkpoint_dir / f"adaptive{suffix}.pt"
    torch.save(gate.state_dict(), ckpt_path)
    log(f"saved results to {output}")
    log(f"saved gate checkpoint to {ckpt_path}")


if __name__ == "__main__":
    main()
