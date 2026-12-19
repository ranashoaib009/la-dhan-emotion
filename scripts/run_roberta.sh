#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="${DATA_DIR:-/kaggle/working/goemotions}"
RESULTS_DIR="${RESULTS_DIR:-/kaggle/working/results}"

# Baseline 5: RoBERTa-base + ASL, 2 seeds.
for seed in 1 2; do
  python -m src.train_transformer \
    --model-name roberta-base --loss asl --seed "$seed" \
    --learning-rate 2e-5 --batch-size 32 --epochs 4 \
    --gamma-neg 4.0 --gamma-pos 1.0 --asl-clip 0.05 \
    --data-dir "$DATA_DIR" --output-dir "$RESULTS_DIR/b5_seed${seed}"
done
