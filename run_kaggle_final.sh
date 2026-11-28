#!/usr/bin/env bash
# Final experiment run: remaining fusion models with proper baseline checkpoints.
# Loads lightgcn + sasrec from checkpoints. Trains: sasgcn, adafuse, scorefuse.
# CrossAttn and MoEFuse are already done — this covers the remaining models.
#
# Usage from Kaggle:
#   SEEDS="42" GIT_PUSH=true GIT_TOKEN=$GIT_TOKEN bash run_kaggle_final.sh book

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATASET="${1:-book}"

export MODELS="${MODELS:-lightgcn sasrec sasgcn adafuse scorefuse}"
export PRETRAIN_EPOCHS="${PRETRAIN_EPOCHS:-20}"
export PATIENCE="${PATIENCE:-30}"
export EVAL_EVERY="${EVAL_EVERY:-10}"
export EPOCHS="${EPOCHS:-100}"

exec bash "$SCRIPT_DIR/run_kaggle.sh" "$DATASET" "${@:2}"
