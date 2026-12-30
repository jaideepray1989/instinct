"""Test candidate complementarity on synthetic item rankings only."""

import math
import unittest
from importlib.util import find_spec

HAS_TORCH = find_spec("torch") is not None
if HAS_TORCH:
    import torch

    from examples.researchers.evidence_blocks import complement


@unittest.skipUnless(HAS_TORCH, "Requires PyTorch")
class ParentSpace(unittest.TestCase):
    def test_basis_removes_shifts_scales_and_dependent_directions(self):
        a = torch.tensor([1.0, -1.0, 0.0]).repeat(4, 1)
        b = torch.tensor([1.0, 1.0, -2.0]).repeat(4, 1)
        shift = torch.arange(4.0)[:, None]
        raw = torch.stack([a, shift - 3 * a, a * 1e3, b * 1e-4, 0 * a])
        original = raw.clone()
        q = complement.basis(raw)
        self.assertEqual(q.dtype, torch.float64)
        self.assertEqual(q.shape, (12, 2))
        torch.testing.assert_close(q.T @ q, torch.eye(2, dtype=q.dtype))
        for column in [a, b]:
            x = column.double().flatten()
            torch.testing.assert_close(q @ (q.T @ x), x)
        self.assertTrue(torch.equal(raw, original))

    def test_flat_and_nearly_collinear_directions(self):
        a = torch.tensor([1.0, -1.0, 0.0], dtype=torch.double).repeat(4, 1)
        b = torch.tensor([1.0, 1.0, -2.0], dtype=torch.double).repeat(4, 1)
        self.assertEqual(complement.basis(torch.ones(2, 4, 3)).shape, (12, 0))
        for delta, rank in [(1e-8, 1), (1e-3, 2)]:
            with self.subTest(delta=delta):
                q = complement.basis(torch.stack([a, a + delta * b]))
                self.assertEqual(q.shape, (12, rank))

    def test_reject_invalid_responses(self):
        for response in [
            torch.ones(4, 3),
            torch.ones(2, 4, 3, 1),
            torch.ones(2, 0, 3),
            torch.ones(2, 4, 3, dtype=torch.long),
            torch.full((2, 4, 3), math.nan),
            torch.full((2, 4, 3), math.inf),
        ]:
            with self.subTest(shape=response.shape), self.assertRaises(ValueError):
                complement.basis(response)


@unittest.skipUnless(HAS_TORCH, "Requires PyTorch")
class ConditionalSignal(unittest.TestCase):
    def setUp(self):
        self.parent = torch.zeros(8, 3, dtype=torch.double)
        self.a = torch.tensor([1.0, -1.0, 0.0], dtype=torch.double).repeat(8, 1)
        self.b = torch.tensor([1.0, 1.0, -2.0], dtype=torch.double).repeat(8, 1)
        self.space = complement.basis(self.a[None])
        self.targets = torch.zeros(8, dtype=torch.long)

    def check_scores(self, changes, signal, novelty):
        out = complement.score(self.parent, changes, self.targets, self.space)
        self.assertEqual(set(out), {"signal", "novelty"})
        for key, expected in (("signal", signal), ("novelty", novelty)):
            self.assertIsInstance(out[key], float)
            self.assertAlmostEqual(out[key], expected, delta=1e-11)

    def test_duplicate_and_shift_only_have_no_signal(self):
        offsets = torch.arange(8.0)[:, None]
        self.check_scores(
            torch.stack([5 * self.a + offsets, self.a * 0 + offsets]), 0, 0
        )

    def test_normalization_uses_energy_before_projection(self):
        # a and b are orthogonal. Removing a leaves b, with target advantage
        # one and energy six out of eight. The original mean square is 8/3.
        changes = self.a + self.b
        self.check_scores(changes[None], 3 / 8, 3 / 4)
        self.check_scores(self.b[None], 1 / 2, 1)
        # Flat directions contribute zero but still count in the average.
        self.check_scores(
            torch.stack([changes, -2 * changes, changes * 0]), 1 / 4, 1 / 2
        )

    def test_signal_uses_parent_probabilities(self):
        self.parent = (
            torch.tensor([0.5, 0.25, 0.25], dtype=torch.double).log().repeat(8, 1)
        )
        # The expectation of b under the parent is 1/4. Its mean square is 2.
        self.check_scores(self.b[None], (3 / 4) ** 2 / 2, 1)

    def test_opposing_batches_and_unequal_agreement(self):
        self.targets[4:] = 2
        # Direction b gives batch means [1,1,-2,-2] / sqrt(2).
        # Mean product over the six unordered distinct pairs is -1/4.
        self.check_scores(self.b[None], -1 / 4, 1)
        self.targets[3] = 2
        # Batch two now has mean -1/2 before normalization. Summing
        # products gives 1.5 across six pairs, before division by two.
        self.check_scores(self.b[None], 1 / 8, 1)

    def test_two_batches_and_empty_parent_space(self):
        self.targets[4:] = 2
        empty = complement.basis(self.parent[None])
        result = complement.score(
            self.parent, self.b[None], self.targets, empty, batches=2
        )
        # The two batch means are 1/sqrt(2) and -2/sqrt(2).
        self.assertAlmostEqual(result["signal"], -1)
        self.assertAlmostEqual(result["novelty"], 1)

    def test_permutation_and_logit_shift_invariance(self):
        g = torch.Generator().manual_seed(814)
        parent = torch.randn((8, 3), generator=g, dtype=torch.double)
        changes = torch.randn((5, 8, 3), generator=g, dtype=torch.double)
        axes = torch.randn((2, 8, 3), generator=g, dtype=torch.double)
        target = torch.arange(8) % 3
        original = complement.score(parent, changes, target, complement.basis(axes))
        rows = [5, 4, 0, 1, 7, 6, 2, 3]
        items = [2, 0, 1]
        shifts = torch.arange(8.0)[:, None]
        new = complement.score(
            parent[rows][:, items] + shifts,
            changes.flip(0)[:, rows][:, :, items] - shifts,
            (target[rows] + 1) % 3,
            complement.basis(axes.flip(0)[:, rows][:, :, items] + shifts),
        )
        for key, value in original.items():
            self.assertAlmostEqual(value, new[key], delta=1e-11)

    def test_invalid_inputs(self):
        args = [self.parent, self.b[None], self.targets, self.space]
        for index, value in [
            (0, self.parent.flatten()),
            (0, self.parent.long()),
            (0, self.parent + math.inf),
            (1, self.b),
            (1, self.b[None, :-1]),
            (1, self.b[None].long()),
            (1, self.b[None] + math.nan),
            (2, self.targets.float()),
            (2, self.targets[:, None]),
            (2, self.targets - 1),
            (2, self.targets + 3),
            (3, self.space[:-1]),
            (3, self.space + math.nan),
            (3, 2 * self.space),
            (3, torch.cat([self.space, self.space], dim=1)),
        ]:
            bad = args.copy()
            bad[index] = value
            with (
                self.subTest(index=index, shape=value.shape),
                self.assertRaises(ValueError),
            ):
                complement.score(*bad)
        for count in (0, 1, 3, 4.0):
            with self.subTest(batches=count), self.assertRaises(ValueError):
                complement.score(*args, batches=count)
