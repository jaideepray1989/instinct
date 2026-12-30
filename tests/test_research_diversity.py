"""Behavioral checks on synthetic DNN slates and GR visits without labels."""

import json
import random
from importlib.util import find_spec
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

from examples.researchers import reserve
from examples.researchers.evidence_blocks import diversity, events, slate

ML = all(find_spec(k) for k in ("numpy", "torch", "scipy", "sklearn"))
if ML:
    import numpy as np
    import torch

    from benchmark.autoresearch import engine


def scorer(expr, bias=0):
    return f"""
import random
import numpy as np
import torch
from torch import nn

class Scorer(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(()))
        random.random()
        np.random.random()
        torch.rand(1)

    def forward(self, x):
        return ({expr}) + {bias}

def build(task):
    return Scorer()
"""


@skipUnless(ML, "Requires CPU architecture dependencies")
class DiversityTests(TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(331)
        self.slate = torch.randint(-6, 7, (32, 16, 8), generator=gen).float()
        self.events = torch.randn(32, 12, 20, generator=gen)
        for start in (0, 8):
            idx = torch.randint(0, 8, (32, 12, 1), generator=gen)
            self.events[..., start : start + 8].zero_().scatter_(-1, idx, 1)

    def measure(self, family, sources):
        x = self.events if family == "gr" else self.slate
        task = SimpleNamespace(id="synthetic", family=family)
        with (
            patch.object(engine, "public_data", return_value=(x,)) as read,
            patch.object(engine, "fit", side_effect=AssertionError("No fits")),
        ):
            result = diversity.profile(task, sources)
            read.assert_called_once_with("synthetic", "train")
            json.dumps(result, allow_nan=False)
            return result

    def test_constant_shifts_and_rng_isolation(self):
        observed = (random.getstate(), np.random.get_state(), torch.get_rng_state())
        source = "(1 + self.w) * x[..., 0]"
        choices = {"original": scorer(source), "offset": scorer(source, 7)}
        result = self.measure("dnn", choices)
        self.assertEqual(random.getstate(), observed[0])
        np.testing.assert_equal(np.random.get_state(), observed[1])
        torch.testing.assert_close(torch.get_rng_state(), observed[2])
        with torch.inference_mode():
            repeat = self.measure("dnn", dict(reversed(choices.items())))
        self.assertEqual(repeat, result)
        (pair,) = result["pairs"]
        self.assertEqual(pair["top1_disagreement"], 0)
        self.assertAlmostEqual(pair["mean_js"], 0, places=14)
        self.assertEqual(pair["relative_update"], 0)

    def test_distinct_directions_with_identical_initial_scores(self):
        result = self.measure(
            "dnn",
            {
                "first": scorer("x[..., 2] + self.w * x[..., 0]"),
                "second": scorer("x[..., 2] + self.w * x[..., 1]"),
            },
        )
        (pair,) = result["pairs"]
        self.assertEqual(pair["top1_disagreement"], 0)
        self.assertAlmostEqual(pair["mean_js"], 0, places=14)
        self.assertGreater(pair["relative_update"], 0.5)
        # For a single weight, a unit perturbation changes each logit by
        # ± the centered coordinate, independent of the random direction.
        coord = self.slate[..., 0].double()
        expected = (coord - coord.mean(-1, keepdim=True)).square().mean().sqrt()
        self.assertAlmostEqual(result["models"]["first"]["rms_update"], expected.item())

    def test_flat_and_opposing(self):
        result = self.measure(
            "dnn",
            {
                "a": scorer("x[..., 0] + self.w"),
                "b": scorer("-x[..., 0]"),
                "c": scorer("x[..., 0] * (1 + self.w)"),
            },
        )
        self.assertEqual(len(result["pairs"]), 3)
        pair = result["pairs"][0]
        self.assertEqual(pair["relative_update"], 0.0)
        self.assertEqual(pair["top1_disagreement"], 1)
        self.assertGreater(pair["mean_js"], 0.1)
        self.assertEqual(result["pairs"][1]["relative_update"], 1)

    def test_real_catalogue_models(self):
        for family, choices in (("dnn", slate.BLOCKS), ("gr", events.BLOCKS)):
            sources = {
                m.name: reserve.compose({"family": family}, m, "direct")
                for m in choices
            }
            report = self.measure(family, sources)
            self.assertEqual(set(report["models"]), set(sources))
            self.assertTrue(all(m["rms_update"] > 0 for m in report["models"].values()))

    def test_zero_start_gates_differ_in_their_response(self):
        base = reserve.compose({"family": "gr"}, events.BLOCKS[0], "direct")
        state = {"family": "gr", "leader": {"source": base}}
        first, second = [
            reserve.compose(state, b, "residual") for b in events.BLOCKS[1:3]
        ]
        result = self.measure("gr", {"a": first, "b": first + "\n", "c": second})
        ab, ac, bc = result["pairs"]
        for pair in (ab, ac, bc):
            self.assertEqual(pair["mean_js"], 0.0)
            self.assertEqual(pair["top1_disagreement"], 0.0)
        self.assertEqual(ab["relative_update"], 0.0)
        self.assertGreater(ac["relative_update"], 0.0)
        self.assertEqual(ac["relative_update"], bc["relative_update"])

    def test_reject_malformed_outputs(self):
        for family, expr in [
            ("dnn", "x[..., 0] * torch.nan"),
            ("dnn", "x[:, :-1, 0]"),
            ("gr", "x.new_ones(len(x), 64)"),
            ("dnn", "self.w.sqrt() * x[..., 0]"),
        ]:
            with self.subTest(family=family, expr=expr), self.assertRaises(ValueError):
                self.measure(family, {"bad": scorer(expr)})
