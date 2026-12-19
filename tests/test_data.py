import unittest

from datasets import Dataset, DatasetDict

from src.data import count_label_cooccurrences, summarize_text_structure


class DataAuditTest(unittest.TestCase):
    def setUp(self):
        self.dataset = DatasetDict(
            {
                "train": Dataset.from_dict(
                    {
                        "text": [
                            "one two",
                            " ".join(["word"] * 33),
                            "",
                        ],
                        "labels": [[0, 1], [1, 0], [0]],
                    }
                )
            }
        )

    def test_counts_cooccurring_labels_once_per_example(self):
        counts = count_label_cooccurrences(self.dataset, ["first", "second"])

        self.assertEqual(counts, {("first", "second"): 2})

    def test_summarizes_token_and_segment_counts(self):
        summary = summarize_text_structure(self.dataset, (32, 50))

        self.assertEqual(summary["median_tokens"], 2)
        self.assertEqual(summary["p90_tokens"], 33)
        self.assertEqual(summary["max_tokens"], 33)
        self.assertEqual(summary["segments_32"], {0: 1, 1: 1, 2: 1})
        self.assertAlmostEqual(summary["k1_rate_32"], 1 / 3)
        self.assertEqual(summary["segments_50"], {0: 1, 1: 2})

    def test_rejects_empty_dataset(self):
        empty = DatasetDict({"train": Dataset.from_dict({"text": [], "labels": []})})

        with self.assertRaisesRegex(ValueError, "empty dataset"):
            summarize_text_structure(empty)


if __name__ == "__main__":
    unittest.main()
