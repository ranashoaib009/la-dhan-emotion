import unittest

import numpy as np

from scripts.bootstrap_test import holm_adjust, paired_bootstrap


class BootstrapTest(unittest.TestCase):
    def test_holm_adjustment_is_monotonic_in_sorted_p_values(self):
        adjusted = holm_adjust([0.04, 0.01, 0.03])

        self.assertTrue(np.all(adjusted >= np.array([0.04, 0.01, 0.03])))
        self.assertEqual(adjusted[1], 0.03)
        self.assertEqual(adjusted[2], 0.06)
        self.assertEqual(adjusted[0], 0.06)

    def test_paired_bootstrap_reports_zero_difference_for_identical_predictions(self):
        y_true = np.array([[1, 0], [0, 1], [1, 1]])
        y_pred = y_true.copy()

        result = paired_bootstrap(
            y_true,
            y_pred,
            y_pred,
            np.random.default_rng(42),
            resamples=100,
        )

        self.assertEqual(result["difference"], 0)
        self.assertEqual(result["bootstrap_ci_95"], [0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
