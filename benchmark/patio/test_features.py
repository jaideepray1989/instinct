"""Tensor-level leakage checks. Run in benchmark/patio with the training dependencies."""
import unittest
import torch
from features import ages, overlap, training_graphs


class Features(unittest.TestCase):
    def setUp(self):
        self.groups = [[(1, [0, 1]), (86401, [2]), (172801, [3]), (345601, [4])]]

    def test_future_items_never_receive_training_edges(self):
        tied, walk = training_graphs(self.groups, torch.tensor([1, 1, 1, 0, 0]))
        for m in (tied, walk):
            self.assertTrue(torch.equal(m, m.T))
            self.assertFalse(m[3:].any())
            self.assertFalse(m.diag().any())
        self.assertTrue(tied[0, 1] > 0)
        self.assertEqual(tied[0, 2], 0)
        self.assertTrue(walk[0, 2] > 0)

    def test_age_anchors_to_last_prefix_event(self):
        a = ages(self.groups, torch.tensor([[-1, 0, 1, 2]]), "val")
        b = ages(self.groups, torch.tensor([[0, 1, 2, 3]]), "test")
        self.assertEqual(a.tolist(), [[0., 1., 1., 0.]])
        self.assertEqual(b.tolist(), [[2., 2., 1., 0.]])
        with self.assertRaises(ValueError):
            ages(self.groups, torch.tensor([[0, 1, 2, 3]]), "val")

    def test_missing_values_and_multivalued_paths(self):
        scores = overlap([set(), set(), {"a", "b"}, {"a", "b"}])
        self.assertEqual(scores[0, 1], 0)
        self.assertEqual(scores[2, 3], 1)
