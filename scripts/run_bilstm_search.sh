#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="${DATA_DIR:-/kaggle/working/goemotions}"
RESULTS_DIR="${RESULTS_DIR:-/kaggle/working/results/hyperparameter_search}"
GLOVE_PATH="${GLOVE_PATH:?Set GLOVE_PATH to the 200-dimensional GloVe text file}"
mkdir -p "$RESULTS_DIR"

for model in flat_bilstm han; do
  case "$model" in
    flat_bilstm) SEED_OFFSET=10 ;;
    han) SEED_OFFSET=20 ;;
  esac

  # Eight distinct, pre-sampled configurations for reproducible random search.
  learning_rates=("1e-3" "5e-4" "2e-3" "7e-4" "1e-3" "3e-4" "8e-4" "1.5e-3")
  dropouts=("0.3" "0.5" "0.4" "0.2" "0.5" "0.3" "0.2" "0.4")
  hidden_dims=(128 128 96 160 192 96 160 192)

  for index in "${!learning_rates[@]}"; do
    trial=$((index + 1))
    trial_seed=$((SEED_OFFSET + trial))
    python -m src.train \
      --model "$model" --loss bce --seed "$trial_seed" \
      --learning-rate "${learning_rates[$index]}" \
      --dropout "${dropouts[$index]}" \
      --hidden-dim "${hidden_dims[$index]}" --epochs 8 \
      --glove-path "$GLOVE_PATH" \
      --data-dir "$DATA_DIR" \
      --output-dir "$RESULTS_DIR/${model}_trial_${trial}"
  done
done
