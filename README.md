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

The loader downloads the Hugging Face `go_emotions` dataset's `simplified`
configuration into `data/cache/`, then prints the split sizes and annotation
count for every label:

```bash
python -m src.data
```

The canonical split sizes are 43,410 training, 5,426 validation, and 5,427
test examples. The audit checks those sizes and reports a clear error if the
downloaded dataset differs. The label counts are derived from the downloaded
dataset, since no expected per-label counts were provided with the project
specification.

## Reproducibility

Use `src.seed.seed_everything(seed)` to seed Python, NumPy, and PyTorch.

## Planned project structure

Model implementations (Flat BiLSTM, HAN, LSAN, LA-DHAN, and Transformer),
configuration files, training/evaluation scripts, and notebooks will be added
as the thesis experiments are developed. `data/` and `results/` are
gitignored except for their directory markers.
