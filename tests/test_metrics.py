import unittest

import numpy as np

from src.metrics import compute_metrics


class ComputeMetricsTest(unittest.TestCase):
    def test_neutral_only_predictions_have_low_macro_f1(self):
        labels = [f"emotion_{index}" for index in range(27)] + ["neutral"]
        y_true = np.eye(len(labels), dtype=int)
        y_pred = np.zeros_like(y_true)
        y_pred[:, -1] = 1

        scores = compute_metrics(y_true, y_pred, labels)

        self.assertLess(scores["macro_f1"], 0.1)
        self.assertEqual(len(scores["per_label_f1"]), len(labels))
        self.assertEqual(scores["per_label_f1"]["neutral"], 2 / 29)

    def test_rejects_mismatched_label_names(self):
        with self.assertRaisesRegex(ValueError, "label names"):
            compute_metrics(np.zeros((1, 2)), np.zeros((1, 2)), ["one"])


if __name__ == "__main__":
    unittest.main()
