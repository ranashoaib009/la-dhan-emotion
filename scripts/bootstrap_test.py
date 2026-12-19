import argparse
import json
from pathlib import Path

import numpy as np


def macro_f1(y_true, y_pred):
    eps = 1e-12
    tp = (y_true * y_pred).sum(axis=0)
    fp = ((1 - y_true) * y_pred).sum(axis=0)
    fn = (y_true * (1 - y_pred)).sum(axis=0)
    scores = 2 * tp / (2 * tp + fp + fn + eps)
    return float(scores.mean())


def paired_bootstrap(
    y_true, baseline_predictions, candidate_predictions, rng, resamples
):
    differences = np.empty(resamples, dtype=np.float64)
    sample_count = len(y_true)
    for index in range(resamples):
        indices = rng.integers(0, sample_count, sample_count)
        differences[index] = (
            macro_f1(y_true[indices], candidate_predictions[indices])
            - macro_f1(y_true[indices], baseline_predictions[indices])
        )
    ci_low, ci_high = np.quantile(differences, [0.025, 0.975])
    p_value = min(
        1.0,
        2
        * min(
            (np.count_nonzero(differences <= 0) + 1) / (resamples + 1),
            (np.count_nonzero(differences >= 0) + 1) / (resamples + 1),
        ),
    )
    return {
        "baseline_macro_f1": macro_f1(y_true, baseline_predictions),
        "candidate_macro_f1": macro_f1(y_true, candidate_predictions),
        "difference": macro_f1(y_true, candidate_predictions)
        - macro_f1(y_true, baseline_predictions),
        "bootstrap_ci_95": [float(ci_low), float(ci_high)],
        "p_value": float(p_value),
    }


def holm_adjust(p_values):
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=np.float64)
    running_max = 0.0
    for rank, index in enumerate(order):
        adjusted_value = (len(p_values) - rank) * p_values[index]
        running_max = max(running_max, adjusted_value)
        adjusted[index] = min(1.0, running_max)
    return adjusted


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--baseline",
        action="append",
        required=True,
        metavar="NAME=DIR",
        help="Baseline name and result directory; repeat for each comparison.",
    )
    parser.add_argument("--candidate-dir", required=True)
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    candidate_predictions = np.load(
        Path(args.candidate_dir) / "test_predictions.npy"
    )
    y_true = np.load(Path(args.candidate_dir) / "test_y_true.npy")
    comparisons = []
    for item in args.baseline:
        if "=" not in item:
            parser.error(f"Baseline must use NAME=DIR syntax: {item}")
        name, directory = item.split("=", 1)
        if not name or not directory:
            parser.error(f"Baseline must use NAME=DIR syntax: {item}")
        baseline_predictions = np.load(
            Path(directory) / "test_predictions.npy"
        )
        if baseline_predictions.shape != candidate_predictions.shape:
            parser.error(f"Prediction shape mismatch for baseline {name}")
        result = paired_bootstrap(
            y_true,
            baseline_predictions,
            candidate_predictions,
            rng,
            args.resamples,
        )
        comparisons.append({"baseline": name, **result})

    adjusted = holm_adjust([result["p_value"] for result in comparisons])
    for result, adjusted_p in zip(comparisons, adjusted):
        result["holm_adjusted_p_value"] = float(adjusted_p)
    print(json.dumps({
        "candidate": str(args.candidate_dir),
        "resamples": args.resamples,
        "comparisons": comparisons,
    }, indent=2))


if __name__ == "__main__":
    main()
