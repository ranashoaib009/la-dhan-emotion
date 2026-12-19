"""Evaluation metrics for multi-label emotion classification."""

from typing import Sequence

import numpy as np
from sklearn.metrics import (
    f1_score,
    hamming_loss,
    jaccard_score,
    precision_score,
    recall_score,
)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_names: Sequence[str] | None = None,
) -> dict[str, float | dict[str, float]]:
    """Compute aggregate and per-label metrics for multi-hot label matrices."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.ndim != 2 or y_pred.ndim != 2:
        raise ValueError("y_true and y_pred must be 2D multi-label matrices")
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"y_true and y_pred must have the same shape; got "
            f"{y_true.shape} and {y_pred.shape}"
        )
    if label_names is None:
        label_names = [f"label_{index}" for index in range(y_true.shape[1])]
    if len(label_names) != y_true.shape[1]:
        raise ValueError(
            f"Expected {y_true.shape[1]} label names, got {len(label_names)}"
        )

    per_label = f1_score(
        y_true, y_pred, average=None, zero_division=0
    )
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "macro_precision": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "micro_precision": float(
            precision_score(y_true, y_pred, average="micro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "micro_recall": float(
            recall_score(y_true, y_pred, average="micro", zero_division=0)
        ),
        "per_label_f1": {
            name: float(score) for name, score in zip(label_names, per_label)
        },
        "hamming_loss": float(hamming_loss(y_true, y_pred)),
        "jaccard_macro": float(
            jaccard_score(y_true, y_pred, average="macro", zero_division=0)
        ),
    }
