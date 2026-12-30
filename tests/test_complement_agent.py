"""A synthetic authoring path for approved residuals."""

import unittest
from copy import deepcopy
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

from examples.researchers.evidence_blocks import complement as cp
from examples.researchers.evidence_blocks import dnn

HAS_ENGINE = all(
    find_spec(k) is not None for k in ("torch", "numpy", "sklearn", "scipy")
)
if HAS_ENGINE:
    import torch

    from benchmark.autoresearch import engine

LEADER = """import torch
from torch import nn

def build(task):
    class Parent(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = nn.Linear(8,1)
        def forward(self,x):
            return self.layer(x).squeeze(-1)
    return Parent()
"""


@unittest.skipUnless(HAS_ENGINE, "Requires CPU architecture dependencies")
class Measurement(unittest.TestCase):
    def setUp(self):
        self.task = SimpleNamespace(
            id="synthetic",
            family="dnn",
            metric="ndcg@10",
            suite="discovery",
            problem="rank items",
        )
        self.history = {
            "family": "dnn",
            "metric": "ndcg@10",
            "problem": "rank items",
            "through": 6,
            "input": [16, 8],
            "leader": {"trial": 5, "source": LEADER},
        }
        self.options = (("A", dnn.BLOCKS[0]), ("B", dnn.BLOCKS[1]))
        p = patch.object(cp.matched, "_pool", return_value=self.options)
        self.pool = p.start()
        self.addCleanup(p.stop)
        self.approved = {
            cp.authored.digest(src)
            for src in [LEADER, *cp.programs(self.history).values()]
        }

    def test_prior_approval_of_every_full_source(self):
        with (
            patch.object(engine, "build") as build,
            patch.object(engine, "public_data") as data,
        ):
            for key in self.approved:
                with self.assertRaises(ValueError):
                    cp.measure(
                        self.task, self.history, approved_programs=self.approved - {key}
                    )
            data.assert_not_called()
            build.assert_not_called()

    def test_projection_reproducible_and_training_only(self):
        x = torch.randn(64, 16, 8, generator=torch.Generator().manual_seed(74))
        y = x[:, :, 0].argmax(1)
        initial = torch.get_rng_state()
        with (
            patch.object(cp, "ROWS", 64),
            patch.object(engine, "public_data", return_value=(x, y)) as data,
            patch.object(
                engine, "fit", side_effect=AssertionError("unexpected training")
            ),
        ):
            scores = cp.measure(
                self.task, self.history, approved_programs=self.approved
            )
            data.assert_called_once_with("synthetic", "train")
            self.pool.return_value = self.options[::-1]
            other = cp.measure(self.task, self.history, approved_programs=self.approved)
        self.assertTrue(torch.equal(initial, torch.get_rng_state()))
        self.assertEqual(scores, other)
        self.assertEqual(sorted(v["rank"] for v in scores.values()), [1, 2])
        self.assertTrue(all(0 <= v["novelty"] <= 1 for v in scores.values()))

    def test_reject_inconsistent_task(self):
        for k, value in [("problem", "other"), ("family", "gr"), ("through", 8)]:
            with self.subTest(k=k), self.assertRaises(ValueError):
                cp.measure(
                    self.task,
                    {**self.history, k: value},
                    approved_programs=self.approved,
                )


class Packet(unittest.TestCase):
    def test_table_only_at_authoring(self):
        choices = cp.matched.menu("gr")
        packet = {
            "stage": "adapt",
            "instructions": "Choose",
            "family": "gr",
            "choices": choices,
        }
        old = {
            label: {"initial": 0.1, "mean": 0.3, "alignment": 0.0, "priority": 0.3}
            for label in choices
        }
        conditional = {
            label: {"signal": 0.0, "novelty": 0.5, "rank": rank}
            for rank, label in enumerate(sorted(choices), 1)
        }
        inputs = deepcopy(packet)
        sent = cp.augment(packet, old, conditional)
        self.assertEqual(packet, inputs)
        self.assertEqual(sent["complement"], conditional)
        self.assertEqual(sent["readout"], old)
        for stage in ("screen", "review"):
            with self.assertRaises(ValueError):
                cp.augment({**packet, "stage": stage}, old, conditional)
        first = min(conditional)
        for field, v in [("rank", 2), ("signal", float("nan")), ("novelty", 1.5)]:
            bad = deepcopy(conditional)
            bad[first][field] = v
            with self.subTest(field=field), self.assertRaises(ValueError):
                cp.augment(packet, old, bad)
        del conditional[first]
        with self.assertRaises(ValueError):
            cp.augment(packet, old, conditional)
