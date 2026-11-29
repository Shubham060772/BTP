#!/usr/bin/env bash
# Run multiple seeds in parallel across available GPUs.
# Each GPU runs all models for one seed independently.
#
# Usage:
#   bash run_parallel_seeds.sh book
#   SEEDS="42 123 456 789 1024" bash run_parallel_seeds.sh book
#   DATA=/path/to/amazon_book.pkl bash run_parallel_seeds.sh book

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATASET="${1:-book}"
SEEDS="${SEEDS:-42 123 456 789 1024}"
DATA="${DATA:-}"
NUM_GPUS=$(python3 -c "import torch; print(max(torch.cuda.device_count(), 1))" 2>/dev/null || echo "1")

MODELS="${MODELS:-lightgcn sasrec sasgcn adafuse scorefuse}"
EPOCHS="${EPOCHS:-100}"
PRETRAIN_EPOCHS="${PRETRAIN_EPOCHS:-20}"
PATIENCE="${PATIENCE:-30}"
EVAL_EVERY="${EVAL_EVERY:-10}"
BATCH_SIZE="${BATCH_SIZE:-4096}"

WORK_DIR="${WORK_DIR:-$SCRIPT_DIR/experiment_runs}"
mkdir -p "$WORK_DIR/logs"

echo "============================================"
echo " AdaFuse Parallel Seed Runner"
echo "============================================"
echo " GPUs available: $NUM_GPUS"
echo " Seeds: $SEEDS"
echo " Models: $MODELS"
echo " Dataset: $DATASET"
echo " Work dir: $WORK_DIR"
echo "============================================"

read -r -a SEED_ARRAY <<< "$SEEDS"

# Resolve data path
DATA_ARGS=""
if [[ -n "$DATA" && -f "$DATA" ]]; then
    DATA_ARGS="--data $DATA"
elif [[ -f "$SCRIPT_DIR/roadmap/data/amazon-book/amazon_book.pkl" ]]; then
    DATA_ARGS="--data $SCRIPT_DIR/roadmap/data/amazon-book/amazon_book.pkl"
fi

run_seed() {
    local seed=$1
    local gpu=$2
    local log_file="$WORK_DIR/logs/seed_${seed}_gpu${gpu}.log"
    local out_dir="$WORK_DIR/results/$DATASET"

    echo "[$(date '+%H:%M:%S')] Starting seed $seed on GPU $gpu → $log_file"

    # Check for existing baselines from repo
    RESUME_FLAG=""
    REPO_CKPT="$SCRIPT_DIR/results/$DATASET/seed_${seed}/checkpoints"
    SEED_CKPT="$out_dir/seed_${seed}/checkpoints"
    if [[ -d "$REPO_CKPT" ]]; then
        mkdir -p "$SEED_CKPT"
        for ckpt in mf.pt lightgcn.pt sasrec.pt; do
            [[ -f "$REPO_CKPT/$ckpt" && ! -f "$SEED_CKPT/$ckpt" ]] && cp "$REPO_CKPT/$ckpt" "$SEED_CKPT/$ckpt"
        done
        RESUME_FLAG="--resume"
    fi

    CUDA_VISIBLE_DEVICES=$gpu python3 "$SCRIPT_DIR/src/run_beauty.py" \
        $DATA_ARGS \
        --output-dir "$out_dir" \
        --seed "$seed" \
        --embedding-dim 64 \
        --batch-size "$BATCH_SIZE" \
        --num-workers 4 \
        --epochs "$EPOCHS" \
        --eval-every "$EVAL_EVERY" \
        --patience "$PATIENCE" \
        --learning-rate 0.001 \
        --pretrain-epochs "$PRETRAIN_EPOCHS" \
        --ranking sampled \
        --models $MODELS \
        $RESUME_FLAG \
        2>&1 | tee "$log_file"

    echo "[$(date '+%H:%M:%S')] Seed $seed finished on GPU $gpu"
}

# Launch seeds across GPUs (round-robin)
PIDS=()
GPU_IDX=0
BATCH_NUM=0

for seed in "${SEED_ARRAY[@]}"; do
    run_seed "$seed" "$GPU_IDX" &
    PIDS+=($!)
    GPU_IDX=$(( (GPU_IDX + 1) % NUM_GPUS ))

    # If all GPUs are busy, wait for current batch to finish
    if [[ ${#PIDS[@]} -ge $NUM_GPUS ]]; then
        echo "[$(date '+%H:%M:%S')] Waiting for batch $BATCH_NUM (${#PIDS[@]} jobs)..."
        FAIL=0
        for pid in "${PIDS[@]}"; do
            wait "$pid" || FAIL=1
        done
        [[ $FAIL -eq 0 ]] || echo "[$(date '+%H:%M:%S')] WARNING: Some jobs in batch $BATCH_NUM failed"
        PIDS=()
        BATCH_NUM=$((BATCH_NUM + 1))
    fi
done

# Wait for remaining
if [[ ${#PIDS[@]} -gt 0 ]]; then
    echo "[$(date '+%H:%M:%S')] Waiting for final batch..."
    for pid in "${PIDS[@]}"; do
        wait "$pid" || true
    done
fi

echo ""
echo "============================================"
echo " All seeds complete. Aggregating..."
echo "============================================"

# Aggregate
python3 "$SCRIPT_DIR/src/aggregate_beauty_results.py" \
    --results-dir "$WORK_DIR/results/$DATASET" \
    --seeds "${SEED_ARRAY[@]}" 2>&1 || echo "Aggregation failed (some seeds may be missing)"

# Print summary
echo ""
echo "============================================"
echo " RESULTS"
echo "============================================"
python3 -c "
import json, os
comp = '$WORK_DIR/results/$DATASET/comparison/comparison.json'
if os.path.exists(comp):
    with open(comp) as f:
        data = json.load(f)
    agg = data.get('aggregate', {})
    print(f'{\"Model\":<12} {\"NDCG@10\":>12} {\"NDCG@20\":>12} {\"Recall@10\":>12} {\"Recall@20\":>12}')
    print('-' * 60)
    for model, metrics in agg.items():
        n10 = metrics['NDCG@10']
        n20 = metrics['NDCG@20']
        r10 = metrics['Recall@10']
        r20 = metrics['Recall@20']
        print(f'{model:<12} {n10[\"mean\"]:>8.4f}±{n10[\"std\"]:.4f} {n20[\"mean\"]:>8.4f}±{n20[\"std\"]:.4f} {r10[\"mean\"]:>8.4f}±{r10[\"std\"]:.4f} {r20[\"mean\"]:>8.4f}±{r20[\"std\"]:.4f}')
else:
    for sdir in sorted(__import__('glob').glob('$WORK_DIR/results/$DATASET/seed_*/summary.json')):
        print(f'\n{sdir}:')
        with open(sdir) as f:
            d = json.load(f)
        for m, v in d.get('aggregate', {}).items():
            print(f'  {m}: NDCG@10={v[\"NDCG@10\"]:.4f}')
"

echo ""
echo "Logs: $WORK_DIR/logs/"
echo "Results: $WORK_DIR/results/$DATASET/"
