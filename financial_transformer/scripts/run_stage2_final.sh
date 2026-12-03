#!/usr/bin/env bash
# Stages 2+3: train the selected config with three seeds for all three input variants, add the
# returns-only tabular ablation, evaluate on the matched holdout once, and compute feature importance.
# Usage: bash financial_transformer/scripts/run_stage2_final.sh <Stage-2 flags printed by summarize_tuning.py>
#   e.g. bash financial_transformer/scripts/run_stage2_final.sh --lr 0.0001 --weight-decay 0.0001 \
#          --dropout 0.1 --embedding-dim 64 --layers 2 --heads 4
# Options via environment: PYTHON=python3  ALLOW_CPU=1 (drop --require-gpu)
set -eo pipefail

if [ "$#" -eq 0 ]; then
  echo "Pass the Stage-2 flags printed by summarize_tuning.py" >&2
  exit 2
fi
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-python}"
GPU=(--require-gpu)
[ "${ALLOW_CPU:-0}" = "1" ] && GPU=()
OUT=financial_transformer/results/matched_tuned
TRAIN=financial_transformer/src/train_patch_transformer.py
MATCHED=financial_transformer/results/matched

for seed in 7 17 27; do
  echo "=== seed $seed"
  "$PYTHON" "$TRAIN" ${GPU[@]+"${GPU[@]}"} --seed "$seed" "$@" \
    --output "$OUT/patch_transformer_${seed}.csv"
  "$PYTHON" "$TRAIN" ${GPU[@]+"${GPU[@]}"} --seed "$seed" "$@" --pca-variance 0.90 \
    --output "$OUT/pca_transformer_${seed}.csv"
  "$PYTHON" "$TRAIN" ${GPU[@]+"${GPU[@]}"} --seed "$seed" "$@" --feature-set returns \
    --output "$OUT/returns_transformer_${seed}.csv"
done

"$PYTHON" financial_transformer/src/run_tabular_baselines.py --feature-set returns \
  --output "$OUT/tabular_returns_predictions.csv"
"$PYTHON" financial_transformer/src/evaluate_matched.py --results "$OUT" \
  --models patch_transformer pca_transformer returns_transformer \
  --tabular "$MATCHED/tabular_predictions.csv" "$OUT/tabular_returns_predictions.csv" \
  --chronos "$MATCHED/chronos_bolt_predictions.csv" \
  --paired-subjects pca_transformer patch_transformer
"$PYTHON" financial_transformer/src/tabular_importance.py
