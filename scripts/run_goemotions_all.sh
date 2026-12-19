#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="${DATA_DIR:-/kaggle/working/goemotions}"
RESULTS_DIR="${RESULTS_DIR:-/kaggle/working/results}"
GLOVE_PATH="${GLOVE_PATH:?Set GLOVE_PATH to the 200-dimensional GloVe text file}"
SEEDS="${SEEDS:-1 2 3}"
B1_LR="${B1_LR:-1e-3}"
B1_DROPOUT="${B1_DROPOUT:-0.3}"
B1_HIDDEN_DIM="${B1_HIDDEN_DIM:-128}"
B2_LR="${B2_LR:-1e-3}"
B2_DROPOUT="${B2_DROPOUT:-0.3}"
B2_HIDDEN_DIM="${B2_HIDDEN_DIM:-128}"
mkdir -p "$RESULTS_DIR"

# Baseline 1: flat BiLSTM + self-attention, 3 seeds
for seed in $SEEDS; do
  python -m src.train --model flat_bilstm --loss bce --seed "$seed" \
    --learning-rate "$B1_LR" --dropout "$B1_DROPOUT" \
    --hidden-dim "$B1_HIDDEN_DIM" \
    --glove-path "$GLOVE_PATH" \
    --data-dir "$DATA_DIR" --output-dir "$RESULTS_DIR/b1_seed${seed}"
done

# Baseline 2: HAN-style hierarchical self-attention, 3 seeds
for seed in $SEEDS; do
  python -m src.train --model han --loss bce --seed "$seed" \
    --learning-rate "$B2_LR" --dropout "$B2_DROPOUT" \
    --hidden-dim "$B2_HIDDEN_DIM" \
    --glove-path "$GLOVE_PATH" \
    --data-dir "$DATA_DIR" --output-dir "$RESULTS_DIR/b2_seed${seed}"
done

# Baseline 3: LSAN-style flat label-aware baseline, 3 seeds
for seed in $SEEDS; do
  python -m src.train --model lsan --loss bce --seed "$seed" \
    --glove-path "$GLOVE_PATH" \
    --data-dir "$DATA_DIR" --output-dir "$RESULTS_DIR/b3_seed${seed}"
done

# Proposed model: full LA-DHAN, 3 seeds
for seed in $SEEDS; do
  python -m src.train --model la_dhan --loss asl \
    --use-label-attention --use-adaptive-fusion --seed "$seed" \
    --glove-path "$GLOVE_PATH" \
    --data-dir "$DATA_DIR" --output-dir "$RESULTS_DIR/la_dhan_seed${seed}"
done
