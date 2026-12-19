# LA-DHAN Emotion

Research implementation for label-aware document-level emotion classification
on GoEmotions. Dataset files and experiment outputs are kept out of version
control.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Audit GoEmotions

`src.data` supports the official Hugging Face `google-research-datasets/go_emotions`
dataset's `simplified` configuration. For offline audit of the verified local
Parquet files, run:

```bash
python scripts/audit_go_emotions.py --data-dir data
```

The canonical split sizes are 43,410 training, 5,426 validation, and 5,427
test examples. The audit checks those sizes and reports a clear error if the
downloaded dataset differs. The label counts are derived from the downloaded
dataset, since no expected per-label counts were provided with the project
specification.

## Reproducibility

Use `src.seed.seed_everything(seed)` to seed Python, NumPy, and PyTorch.

## Thesis progress

- Completed: verified local simplified GoEmotions splits against the official
  Google Research TSV files; reproducible split/label/co-occurrence/token audit;
  aggregate and per-label metric implementation.
- Completed only as a lower bound: neutral-only validation/test sanity baseline.
- Added: Kaggle-ready GoEmotions training/evaluation code for B1, B2, B3,
  B4, B5, LA-DHAN, five ablations, ASL tuning, and bootstrap support.
- Not run locally: GPU-dependent BERT/RoBERTa and BiLSTM/LA-DHAN training
  runs. This machine has CPU-only PyTorch and cannot currently reach the
  Hugging Face model or dataset hosts.

Follow `notebooks/KAGGLE_RUNBOOK.md` for the complete Kaggle procedure.

## Planned project structure

Model implementations (Flat BiLSTM, HAN, LSAN, LA-DHAN, and Transformer),
configuration files, training/evaluation scripts, and notebooks are included.
`data/` and `results/` are gitignored except for their directory markers.
