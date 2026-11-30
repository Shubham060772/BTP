"""Slot 1: SASGCN ensemble sweep — blend SASGCN with SASRec/LightGCN.

Checks whether existing model scores can correct SASGCN's errors.
No training required — pure inference from saved checkpoints.

Produces:
  1. Lambda sweep: (1-λ)*SASGCN_std + λ*E_std for E in {SASRec, LightGCN}
  2. Rank change analysis: rescues, losses, mean NDCG shift
  3. Three-way blend: (1-a-b)*SASGCN + a*SASRec + b*LightGCN

Usage:
    python -I src/diagnose_ensemble.py \
        --data roadmap/data/amazon-book/amazon_book.pkl \
        --checkpoint-dir results/book/seed_42/checkpoints \
        --seed 42 --ranking sampled
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from run_beauty import (
    DEVICE,
    JointHybrid,
    LightGCN,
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
    p.add_argument("--split", choices=("validation", "test"), default="validation")
    p.add_argument("--sasgcn-alt-dir", type=Path, default=None,
                    help="Checkpoint dir for a 2nd SASGCN (different seed) "
                         "to test ensemble diversity vs expert complementarity.")
    return p.parse_args()


def ndcg_at_k(rank, k):
    return 1.0 / math.log2(rank + 1) if rank <= k else 0.0


def rank_of_positive(scores):
    order = np.argsort(-scores)
    return int(np.where(order == 0)[0][0]) + 1


def standardize(scores):
    s = scores.copy()
    std = s.std()
    if std > 1e-8:
        s = (s - s.mean()) / std
    return s


def collect_all_scores(models, data, args):
    """Score every user's candidates with all models."""
    split = args.split
    candidate_seed = args.seed + (10_000 if split == "validation" else 20_000)
    users = evaluation_users(data, args.max_eval_users, candidate_seed)
    all_known = known_items(data)

    for m in models.values():
        m.eval()
        if hasattr(m, "cache_graph"):
            m.cache_graph()

    lgcn_prop = None
    if "lightgcn" in models and isinstance(models["lightgcn"], LightGCN):
        with torch.no_grad():
            lgcn_prop = models["lightgcn"].propagate()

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

            rec = {"num_train": len(data["train"][user])}
            for name, model in models.items():
                if isinstance(model, LightGCN):
                    s = model.score(user_t, items_t, propagated=lgcn_prop)
                else:
                    s = model.score(user_t, items_t, seq_t, len_t)
                rec[name] = s.cpu().numpy()
            records[user] = rec

            if (i + 1) % 5000 == 0:
                log(f"  scored {i+1}/{len(users)} users")

    for m in models.values():
        if hasattr(m, "clear_graph"):
            m.clear_graph()

    return records


def sweep_blend(records, base_name, aux_name, lambdas):
    """Sweep (1-λ)*base_std + λ*aux_std."""
    results = {}
    for lam in lambdas:
        ndcg10, ndcg20, recall10 = [], [], []
        for rec in records.values():
            b = standardize(rec[base_name])
            a = standardize(rec[aux_name])
            blended = (1 - lam) * b + lam * a
            rank = rank_of_positive(blended)
            ndcg10.append(ndcg_at_k(rank, 10))
            ndcg20.append(ndcg_at_k(rank, 20))
            recall10.append(1.0 if rank <= 10 else 0.0)
        results[f"{lam:.2f}"] = {
            "NDCG@10": float(np.mean(ndcg10)),
            "NDCG@20": float(np.mean(ndcg20)),
            "Recall@10": float(np.mean(recall10)),
        }
    return results


def rank_change_analysis(records, base_name, aux_name, best_lambda, k=10):
    """Analyze how blending changes ranks vs pure base."""
    rescues = 0
    losses = 0
    ndcg_changes = []
    total = len(records)

    for rec in records.values():
        b = standardize(rec[base_name])
        a = standardize(rec[aux_name])
        blended = (1 - best_lambda) * b + best_lambda * a

        rank_base = rank_of_positive(b)
        rank_blend = rank_of_positive(blended)

        ndcg_base = ndcg_at_k(rank_base, k)
        ndcg_blend = ndcg_at_k(rank_blend, k)
        ndcg_changes.append(ndcg_blend - ndcg_base)

        if rank_base > k and rank_blend <= k:
            rescues += 1
        elif rank_base <= k and rank_blend > k:
            losses += 1

    return {
        "lambda": best_lambda,
        "k": k,
        "rescues": rescues,
        "losses": losses,
        "net_rescues": rescues - losses,
        "mean_ndcg_change": float(np.mean(ndcg_changes)),
        "median_ndcg_change": float(np.median(ndcg_changes)),
        "pct_improved": float(np.mean([d > 0 for d in ndcg_changes])) * 100,
        "pct_hurt": float(np.mean([d < 0 for d in ndcg_changes])) * 100,
    }


def three_way_sweep(records, k=10):
    """Sweep (1-a-b)*SASGCN + a*SASRec + b*LightGCN on a grid."""
    best_ndcg = -1
    best_params = (0, 0)
    results = []

    for a in np.arange(0, 0.55, 0.05):
        for b in np.arange(0, 0.55 - a, 0.05):
            ndcg_list = []
            for rec in records.values():
                sg = standardize(rec["sasgcn"])
                sr = standardize(rec["sasrec"])
                lg = standardize(rec["lightgcn"])
                blended = (1 - a - b) * sg + a * sr + b * lg
                rank = rank_of_positive(blended)
                ndcg_list.append(ndcg_at_k(rank, k))
            ndcg = float(np.mean(ndcg_list))
            results.append({"a_sasrec": round(a, 2), "b_lightgcn": round(b, 2),
                            "NDCG@10": ndcg})
            if ndcg > best_ndcg:
                best_ndcg = ndcg
                best_params = (round(a, 2), round(b, 2))

    return {
        "best": {"a_sasrec": best_params[0], "b_lightgcn": best_params[1],
                 "NDCG@10": best_ndcg},
        "grid": sorted(results, key=lambda x: -x["NDCG@10"])[:15],
    }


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

    models = {}

    log("loading LightGCN")
    lgcn = LightGCN(data["num_users"], data["num_items"], args.embedding_dim,
                     adjacency).to(DEVICE)
    lgcn.load_state_dict(torch.load(args.checkpoint_dir / "lightgcn.pt", **load_kwargs))
    models["lightgcn"] = lgcn

    log("loading SASRec")
    sasrec = SASRec(data["num_items"], args.embedding_dim, args.max_seq_len).to(DEVICE)
    sasrec.load_state_dict(torch.load(args.checkpoint_dir / "sasrec.pt", **load_kwargs))
    models["sasrec"] = sasrec

    log("loading SASGCN")
    sasgcn = JointHybrid(
        data["num_users"], data["num_items"], args.embedding_dim, args.max_seq_len,
        adjacency, graph_kind="gcn", fusion_kind="concat", graph_layers=2, seq_layers=2,
    ).to(DEVICE)
    sasgcn.load_state_dict(torch.load(args.checkpoint_dir / "sasgcn.pt", **load_kwargs))
    models["sasgcn"] = sasgcn

    if args.sasgcn_alt_dir:
        log("loading SASGCN-alt (different seed) for diversity control")
        sasgcn_alt = JointHybrid(
            data["num_users"], data["num_items"], args.embedding_dim, args.max_seq_len,
            adjacency, graph_kind="gcn", fusion_kind="concat", graph_layers=2, seq_layers=2,
        ).to(DEVICE)
        sasgcn_alt.load_state_dict(
            torch.load(args.sasgcn_alt_dir / "sasgcn.pt", **load_kwargs))
        models["sasgcn_alt"] = sasgcn_alt

    log(f"collecting scores on {args.split} split")
    records = collect_all_scores(models, data, args)
    log(f"scored {len(records)} users")

    # Verify standalone metrics from cache
    log("verifying standalone metrics from cached scores")
    for name in ["sasgcn", "sasrec", "lightgcn"]:
        ndcg = np.mean([ndcg_at_k(rank_of_positive(r[name]), 10) for r in records.values()])
        log(f"  {name}: NDCG@10 = {ndcg:.4f}")

    lambdas = [0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.50, 1.0]

    log("sweeping SASGCN + SASRec blend")
    sasrec_sweep = sweep_blend(records, "sasgcn", "sasrec", lambdas)
    best_sr = max(sasrec_sweep.items(), key=lambda x: x[1]["NDCG@10"])
    log(f"  best λ={best_sr[0]}, NDCG@10={best_sr[1]['NDCG@10']:.4f}")

    log("sweeping SASGCN + LightGCN blend")
    lgcn_sweep = sweep_blend(records, "sasgcn", "lightgcn", lambdas)
    best_lg = max(lgcn_sweep.items(), key=lambda x: x[1]["NDCG@10"])
    log(f"  best λ={best_lg[0]}, NDCG@10={best_lg[1]['NDCG@10']:.4f}")

    log("rank change analysis (SASGCN + SASRec)")
    sr_ranks = rank_change_analysis(records, "sasgcn", "sasrec", float(best_sr[0]))

    log("rank change analysis (SASGCN + LightGCN)")
    lg_ranks = rank_change_analysis(records, "sasgcn", "lightgcn", float(best_lg[0]))

    # SASGCN + SASGCN-alt diversity control (if available)
    alt_sweep = None
    alt_ranks = None
    if "sasgcn_alt" in records[next(iter(records))]:
        log("sweeping SASGCN + SASGCN-alt (diversity control)")
        alt_sweep = sweep_blend(records, "sasgcn", "sasgcn_alt", lambdas)
        best_alt = max(alt_sweep.items(), key=lambda x: x[1]["NDCG@10"])
        log(f"  best λ={best_alt[0]}, NDCG@10={best_alt[1]['NDCG@10']:.4f}")
        alt_ranks = rank_change_analysis(records, "sasgcn", "sasgcn_alt", float(best_alt[0]))

    log("three-way blend sweep")
    three_way = three_way_sweep(records)
    log(f"  best: a_sasrec={three_way['best']['a_sasrec']}, "
        f"b_lightgcn={three_way['best']['b_lightgcn']}, "
        f"NDCG@10={three_way['best']['NDCG@10']:.4f}")

    # Print summary
    print("\n" + "=" * 70)
    print(f"SASGCN + SASRec BLEND ({args.split})")
    print("=" * 70)
    print(f"{'Lambda':<8} {'NDCG@10':>10} {'NDCG@20':>10} {'Recall@10':>10}")
    print("-" * 40)
    for lam, m in sorted(sasrec_sweep.items(), key=lambda x: float(x[0])):
        marker = " <-" if lam == best_sr[0] else ""
        print(f"{lam:<8} {m['NDCG@10']:>10.4f} {m['NDCG@20']:>10.4f} "
              f"{m['Recall@10']:>10.4f}{marker}")

    print(f"\nRank changes at λ={sr_ranks['lambda']}:")
    print(f"  Rescues: {sr_ranks['rescues']}, Losses: {sr_ranks['losses']}, "
          f"Net: {sr_ranks['net_rescues']}")
    print(f"  Mean NDCG change: {sr_ranks['mean_ndcg_change']:.5f}")

    print("\n" + "=" * 70)
    print(f"SASGCN + LightGCN BLEND ({args.split})")
    print("=" * 70)
    print(f"{'Lambda':<8} {'NDCG@10':>10} {'NDCG@20':>10} {'Recall@10':>10}")
    print("-" * 40)
    for lam, m in sorted(lgcn_sweep.items(), key=lambda x: float(x[0])):
        marker = " <-" if lam == best_lg[0] else ""
        print(f"{lam:<8} {m['NDCG@10']:>10.4f} {m['NDCG@20']:>10.4f} "
              f"{m['Recall@10']:>10.4f}{marker}")

    if alt_sweep is not None:
        print("\n" + "=" * 70)
        print(f"SASGCN + SASGCN-alt DIVERSITY CONTROL ({args.split})")
        print("=" * 70)
        print(f"{'Lambda':<8} {'NDCG@10':>10} {'NDCG@20':>10} {'Recall@10':>10}")
        print("-" * 40)
        for lam, m in sorted(alt_sweep.items(), key=lambda x: float(x[0])):
            marker = " <-" if lam == best_alt[0] else ""
            print(f"{lam:<8} {m['NDCG@10']:>10.4f} {m['NDCG@20']:>10.4f} "
                  f"{m['Recall@10']:>10.4f}{marker}")
        print(f"\nRank changes at λ={alt_ranks['lambda']}:")
        print(f"  Rescues: {alt_ranks['rescues']}, Losses: {alt_ranks['losses']}, "
              f"Net: {alt_ranks['net_rescues']}")

    print("\n" + "=" * 70)
    print("THREE-WAY BLEND (top 5)")
    print("=" * 70)
    for entry in three_way["grid"][:5]:
        print(f"  a_sasrec={entry['a_sasrec']:.2f}, b_lightgcn={entry['b_lightgcn']:.2f} "
              f"→ NDCG@10={entry['NDCG@10']:.4f}")

    # Comparison summary
    print("\n" + "=" * 70)
    print("EXPERT COMPLEMENTARITY COMPARISON")
    print("=" * 70)
    print(f"  SASGCN + SASRec     best λ={best_sr[0]}: NDCG@10={best_sr[1]['NDCG@10']:.4f}")
    print(f"  SASGCN + LightGCN   best λ={best_lg[0]}: NDCG@10={best_lg[1]['NDCG@10']:.4f}")
    if alt_sweep is not None:
        print(f"  SASGCN + SASGCN-alt  best λ={best_alt[0]}: NDCG@10={best_alt[1]['NDCG@10']:.4f}")
        sr_gain = best_sr[1]["NDCG@10"] - best_alt[1]["NDCG@10"]
        print(f"\n  SASRec gain over diversity baseline: {sr_gain:+.4f}")
        if sr_gain > 0.005:
            print("  → SASRec provides TRUE complementarity beyond ensemble diversity")
        else:
            print("  → Gain is mostly from ensemble diversity, not expert complementarity")

    output = args.output or (args.checkpoint_dir.parent / "ensemble_diagnosis.json")
    payload = {
        "split": args.split,
        "sasgcn_sasrec_sweep": sasrec_sweep,
        "sasgcn_lightgcn_sweep": lgcn_sweep,
        "best_sasgcn_sasrec": {"lambda": best_sr[0], **best_sr[1]},
        "best_sasgcn_lightgcn": {"lambda": best_lg[0], **best_lg[1]},
        "rank_change_sasrec": sr_ranks,
        "rank_change_lightgcn": lg_ranks,
        "three_way": three_way,
    }
    if alt_sweep is not None:
        payload["sasgcn_sasgcn_alt_sweep"] = alt_sweep
        payload["best_sasgcn_alt"] = {"lambda": best_alt[0], **best_alt[1]}
        payload["rank_change_sasgcn_alt"] = alt_ranks
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as f:
        json.dump(payload, f, indent=2)
    log(f"saved to {output}")


if __name__ == "__main__":
    main()
