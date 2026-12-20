import unittest

import torch

from src.losses import asymmetric_loss


class AsymmetricLossTest(unittest.TestCase):
    def test_negative_examples_push_logits_down(self):
        logits = torch.zeros((1, 2), requires_grad=True)
        targets = torch.zeros((1, 2))

        asymmetric_loss(logits, targets).backward()

        self.assertTrue(torch.all(logits.grad > 0))

    def test_positive_examples_push_logits_up(self):
        logits = torch.zeros((1, 2), requires_grad=True)
        targets = torch.ones((1, 2))

        asymmetric_loss(logits, targets).backward()

        self.assertTrue(torch.all(logits.grad < 0))


if __name__ == "__main__":
    unittest.main()
