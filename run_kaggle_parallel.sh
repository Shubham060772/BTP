#!/usr/bin/env bash
# Parallel final run: splits models across 2 GPUs.
# GPU 0: baselines + SASGCN + ScoreFuse
# GPU 1: baselines + AdaFuse
# ~3h total instead of ~5.5h sequential.
#
# Usage:
#   SEEDS="42" GIT_PUSH=true GIT_TOKEN=$GIT_TOKEN bash run_kaggle_parallel.sh book

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATASET="${1:-book}"
WORK_DIR="${KAGGLE_WORK_DIR:-/kaggle/working/adafuse}"

export PRETRAIN_EPOCHS="${PRETRAIN_EPOCHS:-20}"
export PATIENCE="${PATIENCE:-30}"
export EVAL_EVERY="${EVAL_EVERY:-10}"
export EPOCHS="${EPOCHS:-100}"
export SEEDS="${SEEDS:-42}"
export GIT_PUSH="${GIT_PUSH:-false}"

NUM_GPUS=$(python -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo "0")
echo "[$(date '+%H:%M:%S')] Detected $NUM_GPUS GPU(s)"

if [[ "$NUM_GPUS" -lt 2 ]]; then
    echo "[$(date '+%H:%M:%S')] < 2 GPUs — falling back to sequential run"
    export MODELS="lightgcn sasrec sasgcn adafuse scorefuse"
    exec bash "$SCRIPT_DIR/run_kaggle_final.sh" "$DATASET"
fi

echo "[$(date '+%H:%M:%S')] Running 2 GPU streams in parallel"

# GPU 0: SASGCN + ScoreFuse (needs lightgcn + sasrec loaded first)
CUDA_VISIBLE_DEVICES=0 \
MODELS="lightgcn sasrec sasgcn scorefuse" \
KAGGLE_WORK_DIR="$WORK_DIR/gpu0" \
bash "$SCRIPT_DIR/run_kaggle.sh" "$DATASET" > >(tee "$WORK_DIR/gpu0.log") 2>&1 &
PID0=$!

# GPU 1: AdaFuse (needs lightgcn + sasrec loaded first)
CUDA_VISIBLE_DEVICES=1 \
MODELS="lightgcn sasrec adafuse" \
KAGGLE_WORK_DIR="$WORK_DIR/gpu1" \
bash "$SCRIPT_DIR/run_kaggle.sh" "$DATASET" > >(tee "$WORK_DIR/gpu1.log") 2>&1 &
PID1=$!

echo "[$(date '+%H:%M:%S')] GPU 0 (PID $PID0): sasgcn + scorefuse"
echo "[$(date '+%H:%M:%S')] GPU 1 (PID $PID1): adafuse"

# Wait for both
FAIL=0
wait $PID0 || { echo "[$(date '+%H:%M:%S')] GPU 0 FAILED (exit $?)"; FAIL=1; }
wait $PID1 || { echo "[$(date '+%H:%M:%S')] GPU 1 FAILED (exit $?)"; FAIL=1; }

echo "[$(date '+%H:%M:%S')] Both streams finished"

# Merge results: copy checkpoints + summaries from split work dirs into unified structure
for seed_dir in "$WORK_DIR"/gpu0/results/*/seed_*; do
    seed=$(basename "$seed_dir")
    dataset_name=$(basename "$(dirname "$seed_dir")")
    unified="$WORK_DIR/results/$dataset_name/$seed"
    mkdir -p "$unified/checkpoints"
    cp "$seed_dir"/checkpoints/*.pt "$unified/checkpoints/" 2>/dev/null || true
    # Merge summary.json files
    if [[ -f "$seed_dir/summary.json" ]]; then
        cp "$seed_dir/summary.json" "$unified/summary_gpu0.json"
    fi
done
for seed_dir in "$WORK_DIR"/gpu1/results/*/seed_*; do
    seed=$(basename "$seed_dir")
    dataset_name=$(basename "$(dirname "$seed_dir")")
    unified="$WORK_DIR/results/$dataset_name/$seed"
    mkdir -p "$unified/checkpoints"
    cp "$seed_dir"/checkpoints/*.pt "$unified/checkpoints/" 2>/dev/null || true
    if [[ -f "$seed_dir/summary.json" ]]; then
        cp "$seed_dir/summary.json" "$unified/summary_gpu1.json"
    fi
done

# Merge JSON summaries into one
python3 -c "
import json, glob, os
for seed_dir in glob.glob('$WORK_DIR/results/*/seed_*'):
    merged = {}
    for f in sorted(glob.glob(os.path.join(seed_dir, 'summary_gpu*.json'))):
        with open(f) as fh:
            data = json.load(fh)
        if 'protocol' not in merged:
            merged['protocol'] = data['protocol']
        merged.setdefault('aggregate', {}).update(data.get('aggregate', {}))
    if merged:
        with open(os.path.join(seed_dir, 'summary.json'), 'w') as fh:
            json.dump(merged, fh, indent=2)
        print(f'Merged: {seed_dir}/summary.json')
        for model, metrics in merged.get('aggregate', {}).items():
            ndcg = metrics.get('NDCG@10', 'N/A')
            print(f'  {model}: NDCG@10={ndcg}')
"

# Push merged results
if [[ "$GIT_PUSH" == "true" && -n "${GIT_TOKEN:-}" ]]; then
    cd "$SCRIPT_DIR"
    for seed_dir in "$WORK_DIR"/results/*/seed_*; do
        seed=$(basename "$seed_dir")
        dataset_name=$(basename "$(dirname "$seed_dir")")
        dst="results/$dataset_name/$seed"
        mkdir -p "$dst/checkpoints"
        cp "$seed_dir"/checkpoints/*.pt "$dst/checkpoints/" 2>/dev/null || true
        cp "$seed_dir/summary.json" "$dst/" 2>/dev/null || true
        git add "$dst" 2>/dev/null || true
    done
    if ! git diff --cached --quiet 2>/dev/null; then
        git commit -m "Add parallel run results ($DATASET)"
        git push && echo "[$(date '+%H:%M:%S')] Pushed merged results"
    fi
fi

echo "[$(date '+%H:%M:%S')] Done"
[[ $FAIL -eq 0 ]] || exit 1
