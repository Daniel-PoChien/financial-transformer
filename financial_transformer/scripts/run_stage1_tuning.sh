#!/usr/bin/env bash
# Stage 1: validation-only tuning of both Transformer variants (seed 7), then select one shared config.
# Usage (from anywhere):  bash financial_transformer/scripts/run_stage1_tuning.sh
# Options via environment: PYTHON=python3  ALLOW_CPU=1 (drop --require-gpu)
set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-python}"
GPU=(--require-gpu)
[ "${ALLOW_CPU:-0}" = "1" ] && GPU=()
OUT=financial_transformer/results/tuning
TRAIN=financial_transformer/src/train_patch_transformer.py

tune() {
  local tag=$1; shift
  echo "=== $tag: $*"
  "$PYTHON" "$TRAIN" ${GPU[@]+"${GPU[@]}"} --validation-only --seed 7 --tag "$tag" \
    --output "$OUT/patch_${tag}.csv" "$@"
  "$PYTHON" "$TRAIN" ${GPU[@]+"${GPU[@]}"} --validation-only --seed 7 --tag "$tag" \
    --pca-variance 0.90 --output "$OUT/pca_${tag}.csv" "$@"
}

tune C0 --lr 1e-3
tune C1 --lr 3e-4
tune C2 --lr 1e-4
tune C3 --lr 3e-5
tune C4 --lr 1e-4 --dropout 0.3
tune C5 --lr 1e-4 --weight-decay 1e-2
tune C6 --lr 1e-4 --embedding-dim 32 --layers 1

"$PYTHON" financial_transformer/src/summarize_tuning.py
