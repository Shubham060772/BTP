"""Step 1: Diagnose ScoreFuse — alpha sweep + complementarity analysis.

Loads pretrained LightGCN and SASRec checkpoints, computes per-user scores
on the test set, and answers:
  1. Is there an alpha that beats pure SASRec? (raw + standardized scores)
  2. How often does LightGCN rank the positive in top-K when SASRec misses?
  3. What does the learned ScoreFuse router actually output?

Usage:
    python src/diagnose_fusion.py \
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
    LightGCN,
    SASRec,
    ScoreFusion,
    build_graph,
    evaluation_users,
    known_items,
    pad_sequence,
    sampled_candidates,
    set_seed,
)


def log(msg: str) -> None:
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
    return p.parse_args()


def collect_scores(lightgcn, sasrec, data, args):
    """Compute per-user LightGCN and SASRec scores on the test candidates."""
    users = evaluation_users(data, args.max_eval_users, args.seed + 20_000)
    all_known = known_items(data)
    candidate_seed = args.seed + 20_000

    lightgcn.eval()
    sasrec.eval()
    with torch.no_grad():
        propagated = lightgcn.propagate()

    records = {}
    with torch.no_grad():
        for i, user in enumerate(users):
            positive = data["test"][user][0]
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

            history = data["train"][user] + data["validation"][user]
            padded, length = pad_sequence(history, args.max_seq_len)

            user_t = torch.tensor([user], device=DEVICE)
            items_t = torch.tensor(candidates, device=DEVICE)
            seq_t = torch.tensor([padded], device=DEVICE)
            len_t = torch.tensor([length], device=DEVICE)

            g_scores = lightgcn.score(user_t, items_t, propagated=propagated).cpu().numpy()
            s_scores = sasrec.score(user_t, items_t, seq_t, len_t).cpu().numpy()

            records[user] = {
                "graph_scores": g_scores,
                "seq_scores": s_scores,
                "num_train": len(data["train"][user]),
            }

            if (i + 1) % 5000 == 0:
                log(f"  scored {i+1}/{len(users)} users")

    return records


def ndcg_at_k(rank, k):
    return 1.0 / math.log2(rank + 1) if rank <= k else 0.0


def rank_of_positive(scores):
    """Rank of index 0 (the positive) after descending sort."""
    order = np.argsort(-scores)
    return int(np.where(order == 0)[0][0]) + 1


def alpha_sweep(records, standardize=False):
    """Sweep constant alpha from 0 to 1, return {alpha: {metric: value}}."""
    alphas = np.arange(0, 1.01, 0.05)
    results = {}

    for alpha in alphas:
        ndcg10_list = []
        ndcg20_list = []
        recall10_list = []

        for user, rec in records.items():
            g = rec["graph_scores"].copy()
            s = rec["seq_scores"].copy()

            if standardize:
                g_std = g.std()
                s_std = s.std()
                if g_std > 1e-8:
                    g = (g - g.mean()) / g_std
                if s_std > 1e-8:
                    s = (s - s.mean()) / s_std

            blended = alpha * s + (1 - alpha) * g
            rank = rank_of_positive(blended)
            ndcg10_list.append(ndcg_at_k(rank, 10))
            ndcg20_list.append(ndcg_at_k(rank, 20))
            recall10_list.append(1.0 if rank <= 10 else 0.0)

        key = f"{alpha:.2f}"
        results[key] = {
            "NDCG@10": float(np.mean(ndcg10_list)),
            "NDCG@20": float(np.mean(ndcg20_list)),
            "Recall@10": float(np.mean(recall10_list)),
        }

    return results


def complementarity_analysis(records, k=10):
    """Count how often each model uniquely helps."""
    both_hit = 0
    only_graph = 0
    only_seq = 0
    neither = 0
    total = len(records)

    graph_ranks = []
    seq_ranks = []

    for user, rec in records.items():
        g_rank = rank_of_positive(rec["graph_scores"])
        s_rank = rank_of_positive(rec["seq_scores"])
        graph_ranks.append(g_rank)
        seq_ranks.append(s_rank)

        g_hit = g_rank <= k
        s_hit = s_rank <= k

        if g_hit and s_hit:
            both_hit += 1
        elif g_hit and not s_hit:
            only_graph += 1
        elif not g_hit and s_hit:
            only_seq += 1
        else:
            neither += 1

    return {
        "k": k,
        "total_users": total,
        "both_hit": both_hit,
        "only_graph_hits": only_graph,
        "only_seq_hits": only_seq,
        "neither_hits": neither,
        "both_pct": f"{100*both_hit/total:.1f}%",
        "only_graph_pct": f"{100*only_graph/total:.1f}%",
        "only_seq_pct": f"{100*only_seq/total:.1f}%",
        "neither_pct": f"{100*neither/total:.1f}%",
        "graph_mean_rank": float(np.mean(graph_ranks)),
        "graph_median_rank": float(np.median(graph_ranks)),
        "seq_mean_rank": float(np.mean(seq_ranks)),
        "seq_median_rank": float(np.median(seq_ranks)),
    }


def analyze_by_activity(records, k=10):
    """Split users by activity level and check complementarity."""
    activity = [(u, r["num_train"]) for u, r in records.items()]
    activity.sort(key=lambda x: x[1])

    quartiles = np.percentile([a[1] for a in activity], [25, 50, 75])
    buckets = {
        f"Q1 (≤{int(quartiles[0])} items)": [],
        f"Q2 ({int(quartiles[0])+1}-{int(quartiles[1])} items)": [],
        f"Q3 ({int(quartiles[1])+1}-{int(quartiles[2])} items)": [],
        f"Q4 (>{int(quartiles[2])} items)": [],
    }
    thresholds = [quartiles[0], quartiles[1], quartiles[2], float("inf")]
    bucket_names = list(buckets.keys())

    for user, num_train in activity:
        for i, t in enumerate(thresholds):
            if num_train <= t:
                buckets[bucket_names[i]].append(user)
                break

    results = {}
    for name, user_list in buckets.items():
        subset = {u: records[u] for u in user_list}
        if not subset:
            continue
        g_ndcg = []
        s_ndcg = []
        for u, r in subset.items():
            g_ndcg.append(ndcg_at_k(rank_of_positive(r["graph_scores"]), k))
            s_ndcg.append(ndcg_at_k(rank_of_positive(r["seq_scores"]), k))
        comp = complementarity_analysis(subset, k)
        results[name] = {
            "num_users": len(user_list),
            "graph_NDCG@10": float(np.mean(g_ndcg)),
            "seq_NDCG@10": float(np.mean(s_ndcg)),
            "only_graph_hits": comp["only_graph_hits"],
            "only_seq_hits": comp["only_seq_hits"],
            "complementary_signal": comp["only_graph_hits"] + comp["only_seq_hits"],
        }

    return results


def main():
    args = parse_args()
    set_seed(args.seed)

    log("loading data")
    with args.data.open("rb") as f:
        data = pickle.load(f)
    log(f"users={data['num_users']}, items={data['num_items']}")

    adjacency = build_graph(data["train"], data["num_users"], data["num_items"])

    log("loading LightGCN checkpoint")
    lightgcn = LightGCN(
        data["num_users"], data["num_items"], args.embedding_dim, adjacency
    ).to(DEVICE)
    ckpt_path = args.checkpoint_dir / "lightgcn.pt"
    load_kwargs = {"map_location": DEVICE}
    if hasattr(torch.serialization, "add_safe_globals"):
        load_kwargs["weights_only"] = True
    state = torch.load(ckpt_path, **load_kwargs)
    lightgcn.load_state_dict(state)

    log("loading SASRec checkpoint")
    sasrec = SASRec(data["num_items"], args.embedding_dim, args.max_seq_len).to(DEVICE)
    state = torch.load(args.checkpoint_dir / "sasrec.pt", **load_kwargs)
    sasrec.load_state_dict(state)

    log("collecting per-user scores")
    records = collect_scores(lightgcn, sasrec, data, args)
    log(f"scored {len(records)} users")

    log("running alpha sweep (raw scores)")
    raw_sweep = alpha_sweep(records, standardize=False)
    best_raw = max(raw_sweep.items(), key=lambda x: x[1]["NDCG@10"])
    log(f"  best raw alpha={best_raw[0]}, NDCG@10={best_raw[1]['NDCG@10']:.4f}")

    log("running alpha sweep (standardized scores)")
    std_sweep = alpha_sweep(records, standardize=True)
    best_std = max(std_sweep.items(), key=lambda x: x[1]["NDCG@10"])
    log(f"  best standardized alpha={best_std[0]}, NDCG@10={best_std[1]['NDCG@10']:.4f}")

    log("complementarity analysis (top-10)")
    comp10 = complementarity_analysis(records, k=10)
    log(f"  both hit: {comp10['both_pct']}, only graph: {comp10['only_graph_pct']}, "
        f"only seq: {comp10['only_seq_pct']}, neither: {comp10['neither_pct']}")

    log("complementarity analysis (top-20)")
    comp20 = complementarity_analysis(records, k=20)

    log("activity-based breakdown")
    by_activity = analyze_by_activity(records, k=10)
    for name, stats in by_activity.items():
        log(f"  {name}: {stats['num_users']} users, "
            f"graph={stats['graph_NDCG@10']:.4f}, seq={stats['seq_NDCG@10']:.4f}, "
            f"complementary={stats['complementary_signal']}")

    # Check learned router alpha if scorefuse checkpoint exists
    router_info = {}
    sf_path = args.checkpoint_dir / "scorefuse.pt"
    if sf_path.is_file():
        log("loading ScoreFuse router to inspect learned alpha")
        scorefuse = ScoreFusion(lightgcn, sasrec, args.embedding_dim).to(DEVICE)
        sf_state = torch.load(sf_path, **load_kwargs)
        current = scorefuse.state_dict()
        current.update({k: v.to(DEVICE) for k, v in sf_state.items()})
        scorefuse.load_state_dict(current)

        scorefuse.eval()
        scorefuse.cache_graph()
        alphas = []
        users_list = evaluation_users(data, args.max_eval_users, args.seed + 20_000)
        with torch.no_grad():
            for user in users_list:
                history = data["train"][user] + data["validation"][user]
                padded, length = pad_sequence(history, args.max_seq_len)
                a = scorefuse.alpha(
                    torch.tensor([user], device=DEVICE),
                    torch.tensor([padded], device=DEVICE),
                    torch.tensor([length], device=DEVICE),
                )
                alphas.append(float(a.item()))
        router_info = {
            "mean_alpha": float(np.mean(alphas)),
            "std_alpha": float(np.std(alphas)),
            "min_alpha": float(np.min(alphas)),
            "max_alpha": float(np.max(alphas)),
            "median_alpha": float(np.median(alphas)),
        }
        log(f"  learned router: mean={router_info['mean_alpha']:.4f}, "
            f"std={router_info['std_alpha']:.4f}, "
            f"range=[{router_info['min_alpha']:.4f}, {router_info['max_alpha']:.4f}]")

    # Print summary table
    print("\n" + "=" * 70)
    print("ALPHA SWEEP — Raw Scores")
    print("=" * 70)
    print(f"{'Alpha':<8} {'NDCG@10':>10} {'NDCG@20':>10} {'Recall@10':>10}")
    print("-" * 40)
    for alpha, metrics in sorted(raw_sweep.items(), key=lambda x: float(x[0])):
        marker = " ←" if alpha == best_raw[0] else ""
        print(f"{alpha:<8} {metrics['NDCG@10']:>10.4f} {metrics['NDCG@20']:>10.4f} "
              f"{metrics['Recall@10']:>10.4f}{marker}")

    print("\n" + "=" * 70)
    print("ALPHA SWEEP — Standardized Scores (per-user z-normalization)")
    print("=" * 70)
    print(f"{'Alpha':<8} {'NDCG@10':>10} {'NDCG@20':>10} {'Recall@10':>10}")
    print("-" * 40)
    for alpha, metrics in sorted(std_sweep.items(), key=lambda x: float(x[0])):
        marker = " ←" if alpha == best_std[0] else ""
        print(f"{alpha:<8} {metrics['NDCG@10']:>10.4f} {metrics['NDCG@20']:>10.4f} "
              f"{metrics['Recall@10']:>10.4f}{marker}")

    print("\n" + "=" * 70)
    print("COMPLEMENTARITY (Top-10)")
    print("=" * 70)
    for key, val in comp10.items():
        print(f"  {key}: {val}")

    # Save results
    output = args.output or (args.checkpoint_dir.parent / "fusion_diagnosis.json")
    payload = {
        "alpha_sweep_raw": raw_sweep,
        "alpha_sweep_standardized": std_sweep,
        "best_raw": {"alpha": best_raw[0], **best_raw[1]},
        "best_standardized": {"alpha": best_std[0], **best_std[1]},
        "complementarity_top10": comp10,
        "complementarity_top20": comp20,
        "by_activity": by_activity,
        "router_info": router_info,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as f:
        json.dump(payload, f, indent=2)
    log(f"saved diagnosis to {output}")


if __name__ == "__main__":
    main()
