#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="${DATA_DIR:-/kaggle/working/goemotions}"
RESULTS_DIR="${RESULTS_DIR:-/kaggle/working/results}"
GLOVE_PATH="${GLOVE_PATH:?Set GLOVE_PATH to the 200-dimensional GloVe text file}"
SEEDS="${SEEDS:-1 2 3}"

mkdir -p "$RESULTS_DIR"

# 1. HAN-style is B2.
# 2. LA-DHAN without label-aware attention + ASL.
for seed in $SEEDS; do
  python -m src.train --model la_dhan --loss asl --use-adaptive-fusion \
    --seed "$seed" --data-dir "$DATA_DIR" \
    --glove-path "$GLOVE_PATH" \
    --output-dir "$RESULTS_DIR/abl_no_label_attention_seed${seed}"
done

# 3. LA-DHAN with full label attention and fixed 0.5 fusion + ASL.
for seed in $SEEDS; do
  python -m src.train --model la_dhan --loss asl --use-label-attention \
    --seed "$seed" --data-dir "$DATA_DIR" \
    --glove-path "$GLOVE_PATH" \
    --output-dir "$RESULTS_DIR/abl_fixed_fusion_seed${seed}"
done

# 4. Full architecture with BCE instead of ASL.
for seed in $SEEDS; do
  python -m src.train --model la_dhan --loss bce \
    --use-label-attention --use-adaptive-fusion \
    --seed "$seed" --data-dir "$DATA_DIR" \
    --glove-path "$GLOVE_PATH" \
    --output-dir "$RESULTS_DIR/abl_no_asl_seed${seed}"
done

# 5. Full proposed LA-DHAN.
for seed in $SEEDS; do
  python -m src.train --model la_dhan --loss asl \
    --use-label-attention --use-adaptive-fusion \
    --seed "$seed" --data-dir "$DATA_DIR" \
    --glove-path "$GLOVE_PATH" \
    --output-dir "$RESULTS_DIR/abl_full_seed${seed}"
done
