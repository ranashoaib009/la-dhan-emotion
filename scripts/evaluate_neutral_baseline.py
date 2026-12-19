import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.metrics import compute_metrics


LABEL_NAMES = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval",
    "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
    "joy", "love", "nervousness", "optimism", "pride", "realization",
    "relief", "remorse", "sadness", "surprise", "neutral",
]
PARQUETS = {
    "validation": "validation-00000-of-00001.parquet",
    "test": "test-00000-of-00001.parquet",
}


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    output_dir = root / "results" / "neutral_baseline"
    output_dir.mkdir(parents=True, exist_ok=True)
    run_rows = []

    for split_name, filename in PARQUETS.items():
        frame = pd.read_parquet(root / "data" / filename)
        y_true = np.zeros((len(frame), len(LABEL_NAMES)), dtype=np.int8)
        for row_index, label_ids in enumerate(frame["labels"]):
            y_true[row_index, list(label_ids)] = 1

        logits = np.full(y_true.shape, -10.0, dtype=np.float32)
        logits[:, -1] = 10.0
        y_pred = (logits >= 0).astype(np.int8)
        metrics = compute_metrics(y_true, y_pred, LABEL_NAMES)

        np.save(output_dir / f"{split_name}_logits.npy", logits)
        np.save(output_dir / f"{split_name}_predictions.npy", y_pred)
        pd.DataFrame(y_pred, columns=LABEL_NAMES).to_csv(
            output_dir / f"{split_name}_predictions.csv", index=False
        )
        (output_dir / f"{split_name}_metrics.json").write_text(
            json.dumps(metrics, indent=2), encoding="utf-8"
        )

        print(f"{split_name}:")
        for name in (
            "macro_f1", "micro_f1", "macro_precision", "micro_precision",
            "macro_recall", "micro_recall", "hamming_loss", "jaccard_macro",
        ):
            print(f"  {name}: {metrics[name]:.6f}")

        run_rows.append({
            "model": "neutral-only lower bound",
            "seed": "N/A",
            "split": split_name,
            "config": "predict neutral=1, all other labels=0",
            "macro_f1": metrics["macro_f1"],
            "micro_f1": metrics["micro_f1"],
            "prediction_path": str(output_dir / f"{split_name}_predictions.csv"),
        })

    log_path = root / "results" / "run_log.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(run_rows).to_csv(log_path, mode="a", header=not log_path.exists(), index=False)


if __name__ == "__main__":
    main()
