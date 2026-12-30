"""Check readout perturbations on synthetic slates and event histories."""

import math
import random
import unittest
from hashlib import sha256
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

from examples.researchers import reserve
from examples.researchers.evidence_blocks import dnn, gr, matched, readout

HAS_TORCH = find_spec("torch") is not None
HAS_ENGINE = HAS_TORCH and all(find_spec(k) for k in ("numpy", "scipy", "sklearn"))
if HAS_TORCH:
    import torch
if HAS_ENGINE:
    import numpy as np

    from benchmark.autoresearch import engine


@unittest.skipUnless(HAS_TORCH, "Requires PyTorch")
class AlignmentTests(unittest.TestCase):
    def test_batch_centering_and_distinct_pairs_within_each_seed(self):
        scores = torch.tensor(
            [
                [[1, 0], [0.5, 0], [1, 0.5]],
                [[0, 1], [0.5, 0], [0.25, 0.25]],
            ]
        )
        original = scores.clone()
        # The three unordered pair products average to 5/48 and -1/24.
        expected = (5 / 48 - 1 / 24) / 2
        actual = readout.alignment(scores)
        self.assertIsInstance(actual, float)
        self.assertAlmostEqual(actual, expected)
        self.assertTrue(torch.equal(original, scores))
        self.assertAlmostEqual(readout.alignment(scores.flip((0, 1, 2))), expected)

    def test_opposing_batches_and_flat_responses(self):
        scores = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
        self.assertAlmostEqual(readout.alignment(scores), -0.25)
        scores[0, 0] = 0.5
        self.assertEqual(readout.alignment(scores), 0.0)

    def test_invalid_scores(self):
        for shape in ((2, 2), (0, 2, 2), (1, 1, 2), (1, 2, 1), (1, 2, 2, 2)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                readout.alignment(torch.ones(shape))
        with self.assertRaises(ValueError):
            readout.alignment(torch.zeros(1, 2, 2, dtype=torch.long))
        for bad in (math.nan, math.inf, -math.inf, -0.001, 1.001):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                readout.alignment(torch.tensor([[[0.0, 1.0], [bad, 0.0]]]))


def approvals(family, pool):
    return {
        sha256(
            reserve.compose({"family": family}, block, "direct").encode()
        ).hexdigest()
        for _, block in pool
    }


LINEAR = reserve.ReviewedBlock(
    "synthetic",
    "linear",
    "Sort by one coordinate with a zero-initialized weight.",
    """import torch
from torch import nn

class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.readout = nn.Linear(1, 1, bias=False)
        nn.init.zeros_(self.readout.weight)
        self.register_buffer("scale", torch.ones(()))

    def forward(self, x):
        return self.readout(self.scale * x[..., :1]).squeeze(-1)
""",
)


@unittest.skipUnless(HAS_ENGINE, "Requires CPU architecture dependencies")
class MeasurementTests(unittest.TestCase):
    def setUp(self):
        self.task = SimpleNamespace(
            id="synthetic", family="dnn", suite="discovery", metric="ndcg@10"
        )
        self.pool = (("B1", dnn.BLOCKS[0]), ("B2", dnn.BLOCKS[1]))

    def test_entire_pool_needs_exact_program_approval_before_execution(self):
        approved = approvals("dnn", self.pool[:1])
        approved.add(sha256(self.pool[1][1].source.encode()).hexdigest())
        with (
            patch.object(matched, "_pool", return_value=self.pool),
            patch.object(engine, "public_data") as data,
            patch.object(engine, "build") as build,
        ):
            with self.assertRaises(ValueError):
                readout.measure(self.task, approved_programs=approved)
            build.assert_not_called()
            data.assert_not_called()

    def test_only_discovery_ranking_tasks(self):
        approved = approvals("dnn", self.pool)
        with (
            patch.object(matched, "_pool", return_value=self.pool),
            patch.object(engine, "public_data") as data,
        ):
            for field, value in (
                ("family", "sets"),
                ("suite", "search"),
                ("metric", "nll"),
            ):
                with (
                    self.subTest(field=field),
                    patch.object(self.task, field, value),
                    self.assertRaises(ValueError),
                ):
                    readout.measure(self.task, approved_programs=approved)
            data.assert_not_called()

    def test_insufficient_or_mismatched_rows_fail_before_build(self):
        x = torch.zeros(256, 16, 8)
        y = torch.arange(256) % 16
        for n, m in ((255, 255), (256, 255)):
            with (
                self.subTest(inputs=n, targets=m),
                patch.object(engine, "build") as build,
                self.assertRaises(ValueError),
            ):
                self.measure(self.pool, x[:n], y[:m])
            build.assert_not_called()

    def measure(self, pool, x, y):
        approved = approvals(self.task.family, pool)
        with (
            patch.object(matched, "_pool", return_value=pool),
            patch.object(engine, "public_data", return_value=(x, y)) as data,
            patch.object(engine, "fit", side_effect=AssertionError("No fits")),
        ):
            report = readout.measure(self.task, approved_programs=approved)
        data.assert_called_once_with(self.task.id, "train")
        self.assertEqual(set(report), set(dict(pool)))
        for row in report.values():
            self.assertEqual(set(row), {"initial", "mean", "alignment", "priority"})
            for value in row.values():
                self.assertIsInstance(value, float)
                self.assertTrue(math.isfinite(value))
            self.assertAlmostEqual(
                row["priority"], row["mean"] + math.sqrt(max(0, row["alignment"]))
            )
        return report

    def test_deterministic_in_any_pool_order_and_isolated_from_caller(self):
        generator = torch.Generator().manual_seed(528)
        x = torch.randn(280, 16, 8, generator=generator)
        y = torch.arange(len(x)) % 16
        original = x.clone(), y.clone()
        rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
        report = self.measure(self.pool, x, y)
        self.assertEqual(random.getstate(), rng[0])
        np.testing.assert_equal(np.random.get_state(), rng[1])
        self.assertTrue(torch.equal(torch.get_rng_state(), rng[2]))
        self.assertTrue(torch.equal(x, original[0]))
        self.assertTrue(torch.equal(y, original[1]))
        repeat = self.measure(self.pool[::-1], x[:256], y[:256])
        self.assertEqual(repeat, report)

    def test_gr_joint_item_target(self):
        self.task.family = "gr"
        x = torch.zeros(256, 12, 20)
        x[..., 7] = x[..., 15] = 1
        y = torch.full((256,), 63)
        row = self.measure((("B1", gr.BLOCKS[1]),), x, y)["B1"]
        # Every visit points at the target, independent of attention scores.
        self.assertAlmostEqual(row["initial"], 1.0)
        self.assertAlmostEqual(row["mean"], 1.0)
        self.assertAlmostEqual(row["alignment"], 0.0)

    def test_paired_directions_are_functional_and_preserve_initial_ties(self):
        build = engine.build
        instances = []

        def track(*args):
            net = build(*args)
            state = net.state_dict(keep_vars=True)
            weight = net.correction.readout.weight
            # A temporary in-place perturbation would also change this reference.
            net.register_forward_pre_hook(lambda *_: self.assertEqual(weight.item(), 0))
            instances.append(
                (net, {k: (v, v.detach().clone()) for k, v in state.items()})
            )
            return net

        x = torch.zeros(256, 16, 8)
        x[..., 0] = torch.arange(16)
        y = torch.full((256,), 15)
        with patch.object(engine, "build", side_effect=track):
            row = self.measure((("B1", LINEAR),), x, y)["B1"]
        tied = sum(1 / math.log2(rank + 1) for rank in range(1, 11)) / 16
        self.assertAlmostEqual(row["initial"], tied)
        # Each direction pair puts the target first once and last once.
        self.assertAlmostEqual(row["mean"], 0.5)
        self.assertAlmostEqual(row["alignment"], 0.25)
        self.assertEqual(len(instances), 3)
        for net, initial in instances:
            current = net.state_dict(keep_vars=True)
            for name, (original, value) in initial.items():
                self.assertIs(current[name], original)
                self.assertTrue(torch.equal(original, value))
                self.assertIsNone(original.grad)

    def test_opposing_batches_have_no_priority_bonus(self):
        x = torch.zeros(256, 16, 8)
        x[..., 0] = torch.arange(16)
        y = torch.tensor([0, 15, 0, 15]).repeat_interleave(64)
        row = self.measure((("B1", LINEAR),), x, y)["B1"]
        # Two of six batch pairs agree, the other four disagree.
        self.assertAlmostEqual(row["alignment"], -1 / 12)
        self.assertAlmostEqual(row["priority"], 0.5)


class ReadoutInputs(unittest.TestCase):
    def setUp(self):
        self.packet = {
            "stage": "adapt",
            "family": "dnn",
            "instructions": "Pick a block.",
            "choices": matched.menu("dnn"),
        }
        self.profile = {
            k: {"initial": 0.3, "mean": 0.2, "alignment": 0.0625, "priority": 0.45}
            for k in self.packet["choices"]
        }
        self.key = min(self.profile)

    def test_all_blocks_appear_once_and_only_for_author(self):
        informed = readout.augment(self.packet, self.profile)
        self.assertEqual(len(informed["readout"]), 24)
        self.assertEqual(informed["readout"], self.profile)
        self.assertIn("public training", informed["instructions"])
        self.assertNotIn("readout", self.packet)
        informed["readout"][self.key]["mean"] = 0.9
        self.assertEqual(self.profile[self.key]["mean"], 0.2)
        for stage in ("review", "screen"):
            with self.assertRaises(ValueError):
                readout.augment({**self.packet, "stage": stage}, self.profile)

    def test_reject_untrusted_or_missing_data(self):
        with self.assertRaises(ValueError):
            readout.augment({**self.packet, "choices": {}}, self.profile)
        for k, v in (
            ("initial", math.nan),
            ("mean", True),
            ("priority", 0.2),
            ("alignment", 0.6),
        ):
            profile = {**self.profile, self.key: {**self.profile[self.key], k: v}}
            with self.subTest(k=k), self.assertRaises(ValueError):
                readout.augment(self.packet, profile)
        del self.profile[self.key]
        with self.assertRaises(ValueError):
            readout.augment(self.packet, self.profile)

    def test_pinned_program_identifiers(self):
        import json
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        records = json.loads(
            (
                root / "examples/researchers/results/readout/approved-direct.json"
            ).read_text()
        )
        self.assertEqual(set(records), {"dnn", "gr"})
        for family, expected in records.items():
            reviewed = {
                k: sha256(
                    reserve.compose({"family": family}, block, "direct").encode()
                ).hexdigest()
                for k, block in matched._pool(family)
            }
            self.assertEqual(len(reviewed), 24)
            self.assertEqual(expected, reviewed)
