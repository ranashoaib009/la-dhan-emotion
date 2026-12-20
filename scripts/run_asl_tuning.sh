#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="${DATA_DIR:-/kaggle/working/goemotions}"
RESULTS_DIR="${RESULTS_DIR:-/kaggle/working/results/asl_tuning}"
GLOVE_PATH="${GLOVE_PATH:?Set GLOVE_PATH to the 200-dimensional GloVe text file}"
mkdir -p "$RESULTS_DIR"

# Eight approved ASL configurations. gamma_neg, gamma_pos, clip.
configs=("4.0 1.0 0.05" "3.0 1.0 0.05" "5.0 1.0 0.05"
         "4.0 0.5 0.05" "4.0 2.0 0.05" "4.0 1.0 0.02"
         "4.0 1.0 0.10" "2.0 1.0 0.05")

for index in "${!configs[@]}"; do
  read -r gamma_neg gamma_pos clip <<< "${configs[$index]}"
  trial=$((index + 1))
  python -m src.train \
    --model la_dhan --loss asl --use-label-attention --use-adaptive-fusion \
    --seed "$trial" --epochs 10 \
    --gamma-neg "$gamma_neg" --gamma-pos "$gamma_pos" --asl-clip "$clip" \
    --glove-path "$GLOVE_PATH" \
    --skip-test-evaluation \
    --data-dir "$DATA_DIR" \
    --output-dir "$RESULTS_DIR/asl_trial_${trial}"
done
