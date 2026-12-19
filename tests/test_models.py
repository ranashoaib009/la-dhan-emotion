import unittest

import torch

from src.models.flat_bilstm import FlatBiLSTMAttention
from src.models.han import HAN
from src.models.ladhan import LA_DHAN
from src.models.lsan import LSAN


class ModelShapeTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.input_ids = torch.tensor(
            [
                [[1, 2, 0], [3, 0, 0], [0, 0, 0]],
                [[4, 5, 6], [7, 8, 0], [0, 0, 0]],
            ]
        )
        self.attention_mask = (self.input_ids != 0).long()
        self.segment_mask = self.attention_mask.sum(dim=-1).gt(0).long()

    def test_flat_bilstm_preserves_batch_and_label_dimensions(self):
        model = FlatBiLSTMAttention(10, 4, embedding_dim=8, hidden_dim=5)
        flat_ids = self.input_ids.reshape(2, -1)
        flat_mask = self.attention_mask.reshape(2, -1)

        logits, weights = model(flat_ids, flat_mask)

        self.assertEqual(logits.shape, (2, 4))
        self.assertTrue(torch.allclose(weights.sum(1), torch.ones(2)))

    def test_lsan_preserves_batch_and_label_dimensions(self):
        model = LSAN(10, 4, embedding_dim=8, hidden_dim=5)

        logits, _ = model(
            self.input_ids.reshape(2, -1),
            self.attention_mask.reshape(2, -1),
        )

        self.assertEqual(logits.shape, (2, 4))

    def test_han_attention_sums_to_one_over_valid_segments(self):
        model = HAN(
            10, 4, embedding_dim=8, word_hidden_dim=5, segment_hidden_dim=6
        )

        logits, weights = model(
            self.input_ids, self.attention_mask, self.segment_mask
        )

        self.assertEqual(logits.shape, (2, 4))
        self.assertTrue(torch.allclose(weights.sum(1), torch.ones(2)))

    def test_ladhan_attention_and_ablation_shapes(self):
        for use_label_attention, use_adaptive_fusion in (
            (True, True),
            (True, False),
            (False, False),
        ):
            model = LA_DHAN(
                10,
                4,
                embedding_dim=8,
                word_hidden_dim=5,
                segment_hidden_dim=6,
                use_label_attention=use_label_attention,
                use_adaptive_fusion=use_adaptive_fusion,
            )
            logits, weights = model(
                self.input_ids, self.attention_mask, self.segment_mask
            )

            self.assertEqual(logits.shape, (2, 4))
            self.assertEqual(weights.shape, (2, 4, 3))
            self.assertTrue(
                torch.allclose(weights.sum(-1), torch.ones(2, 4))
            )


if __name__ == "__main__":
    unittest.main()
