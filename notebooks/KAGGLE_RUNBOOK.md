# Kaggle Runbook for LA-DHAN Thesis

This runbook uses the verified local simplified GoEmotions Parquet files.
It does not alter the thesis architecture or add models outside the synopsis.

## 1. Kaggle setup

1. Open `https://www.kaggle.com/code` and create a new notebook.
2. Turn **Internet** on.
3. Select **GPU T4 x2** or the largest GPU available in the session.
4. Under **Add Input**, attach the Kaggle dataset containing:
   - `train-00000-of-00001.parquet` (Kaggle upload may append ` (1)`)
   - `validation-00000-of-00001.parquet`
   - `test-00000-of-00001.parquet`
5. Upload or attach the repository in the notebook input. The repository must
   contain `src/train.py`, `src/train_transformer.py`, and `scripts/`.
6. Run `nvidia-smi`.

## 2. Install and locate files

```bash
pip install transformers
cd /kaggle/input/<repo-dataset>
```

Use Kaggle's preinstalled PyTorch build; avoid reinstalling `torch` into the
GPU environment. The data setup cell copies the Parquet files and handles
Kaggle's optional `(1)` filename suffix:

```python
import glob, shutil
from pathlib import Path

files = {
    "train-00000-of-00001*.parquet": "train-00000-of-00001_1.parquet",
    "validation-00000-of-00001.parquet": "validation-00000-of-00001.parquet",
    "test-00000-of-00001.parquet": "test-00000-of-00001.parquet",
}
data_dir = Path("/kaggle/working/goemotions")
data_dir.mkdir(parents=True, exist_ok=True)
for pattern, destination_name in files.items():
    matches = glob.glob(f"/kaggle/input/**/{pattern}", recursive=True)
    if not matches:
        raise FileNotFoundError(pattern)
    shutil.copy2(matches[0], data_dir / destination_name)
```

Attach the 200-dimensional GloVe text file as another Kaggle input, then set:

```bash
export GLOVE_PATH=/kaggle/input/<glove-dataset>/glove.6B.200d.txt
```

The loader caches vectors under `/kaggle/working/goemotions/.cache/` after the
first read. It fails clearly if an emotion-label vector is missing; use the
GloVe version specified by your approved methodology.

## 3. Data gate

Before training, run:

```bash
python scripts/audit_go_emotions.py --data-dir /kaggle/working/goemotions
python -m unittest discover -s tests -v
```

Stop if split sizes differ from:

- train: 43,410
- validation: 5,426
- test: 5,427

## 4. Model runs

The scripts use 3 seeds for BiLSTM/LA-DHAN and 2 seeds for transformers.

### Hyperparameter search

Run B1 and B2 eight random trials first:

```bash
bash scripts/run_bilstm_search.sh
```

Compare their `run_log.csv` validation macro-F1 values. Record the selected
values in `configs/goemotions_b1_bilstm.yaml` and
`configs/goemotions_b2_han.yaml`, then set the matching environment variables
for the final run. Example:

```bash
export B1_LR=0.001 B1_DROPOUT=0.3 B1_HIDDEN_DIM=128
export B2_LR=0.0005 B2_DROPOUT=0.5 B2_HIDDEN_DIM=160
```

Run the selected models and other required baselines:

```bash
bash scripts/run_goemotions_all.sh
bash scripts/run_transformers.sh
```

`run_goemotions_all.sh` runs B1, B2, B3, and full LA-DHAN on seeds 1–3.
`run_transformers.sh` runs B4 (BERT+BCE) on seeds 1–2. Review its validation
scores against the expected ~0.46 sanity range before running B5:

```bash
bash scripts/run_roberta.sh
```

## 5. B4 sanity gate

Run B4 before later model work. It should land near **0.46 macro-F1** on
validation/test. If it does not, fix tokenization, label conversion, threshold,
or training first. Do not report it as successful until the validation and test
scores are saved.

## 6. LA-DHAN ASL tuning

Run about eight configurations:

```bash
bash scripts/run_asl_tuning.sh
```

Select one global threshold on validation and lock the final ASL configuration.
The tuning runner skips test evaluation. Do not evaluate on test until the final
configuration is locked.

## 7. Ablations

After the final LA-DHAN configuration is locked:

```bash
bash scripts/run_ablations.sh
```

This covers the five configurations from the synopsis:

1. HAN-style B2
2. LA-DHAN without label-aware attention
3. LA-DHAN fixed 0.5/0.5 fusion
4. Full architecture with BCE instead of ASL
5. Full LA-DHAN

## 8. Statistics

Save `test_predictions.npy`, `test_y_true.npy`, and test logits for each run.
Run paired bootstrap against each baseline and apply Holm correction.

```bash
python scripts/bootstrap_test.py \
  --baseline B1=/kaggle/working/results/b1_seed1 \
  --baseline B2=/kaggle/working/results/b2_seed1 \
  --baseline B3=/kaggle/working/results/b3_seed1 \
  --baseline B4=/kaggle/working/results/b4_seed1 \
  --baseline B5=/kaggle/working/results/b5_seed1 \
  --candidate-dir /kaggle/working/results/la_dhan_seed1
```

Run the comparison per matched seed and report the seed-specific bootstrap
results alongside the across-seed metrics. Holm-adjusted p-values are emitted
across the baseline comparisons in each invocation.

## 9. SemEval reduced protocol

The reduced protocol is explicitly limited to LA-DHAN, B2, and B5 with 3 seeds
and 11 emotion labels. Before use:

1. Verify Hugging Face mirror split sizes:
   6,838 train / 886 validation / 3,259 test.
2. Compare 11 emotion names with the official SemEval label set.
3. Cite the task paper and official task archive.
4. Record the mirror-license limitation.

SemEval is a later limitation, not an extra primary-dataset experiment.

## 10. Outputs

Before ending the session, save:

- logits
- predictions
- validation/test metrics JSON
- checkpoints
- run log
- seed/config

Download `/kaggle/working/results` using Kaggle's **Save Version** or the
**Download** option.
