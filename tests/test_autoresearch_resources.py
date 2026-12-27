"""CPU profiling and descriptive comparisons for architecture experiments."""

import json
import random
import unittest
from importlib.util import find_spec
from unittest import mock

HAS_ML = all(find_spec(name) for name in ("numpy", "torch", "sklearn", "scipy"))
if HAS_ML:
    import numpy as np
    import torch
    from torch import nn

    from benchmark.autoresearch import engine, resources


@unittest.skipUnless(HAS_ML, "Requires the optional PyTorch environment")
class ResourceTests(unittest.TestCase):
    def test_validation_only_profile(self):
        task = engine.TASKS["search.dnn.ad-fields"]
        batch = torch.ones(15, 3)
        net = nn.Sequential(nn.Linear(3, 8), nn.ReLU(), nn.Linear(8, 2))
        net.register_buffer("counts", torch.zeros(2, dtype=torch.int64))
        before = torch.get_rng_state(), random.getstate(), np.random.get_state()
        with (
            mock.patch.object(
                engine, "public_data", return_value=(batch, None)
            ) as data,
            mock.patch.object(engine, "build", return_value=net),
            mock.patch.object(engine, "fit", side_effect=AssertionError),
        ):
            row = resources.profile(task, {"config": task.baseline})
        data.assert_called_once_with(task.id, "val")
        self.assertFalse(net.training)
        self.assertEqual(row["elements"], 52)
        self.assertEqual(row["model_bytes"], 50 * 4 + 2 * 8)
        self.assertEqual(row["largest_module_output_bytes"], 15 * 8 * 4)
        self.assertEqual(row["output_bytes"], 15 * 2 * 4)
        self.assertFalse(any(m._forward_hooks for m in net.modules()))
        self.assertEqual(row["batch_size"], 15)
        self.assertGreater(row["latency_ms"], 0)
        self.assertGreaterEqual(row["latency_mad_ms"], 0)
        self.assertEqual(row["repeats"], resources.REPEATS)
        self.assertTrue(torch.equal(before[0], torch.get_rng_state()))
        self.assertEqual(before[1], random.getstate())
        np.testing.assert_equal(before[2], np.random.get_state())
        json.dumps(row, allow_nan=False)

    def test_real_model(self):
        task = engine.TASKS["plateau.slm.statement"]
        candidate = {"config": task.baseline}
        row = resources.profile(task, candidate)
        self.assertEqual(
            row["elements"], sum(engine.size(engine.build(task, candidate)))
        )
        self.assertGreaterEqual(row["largest_module_output_bytes"], row["output_bytes"])

    def test_frontier_directions_and_noise(self):
        a = {
            "model_bytes": 100,
            "latency_ms": 10,
            "latency_mad_ms": 0.2,
            "batch_size": 8,
            "device": "cpu",
            "threads": 1,
            "weights": "seeded_untrained",
        }
        b = dict(a, model_bytes=90, latency_ms=10.55)
        result = resources.pareto("nll", 1, 0.8, a, b)
        self.assertEqual(result["relation"], "dominates")
        self.assertEqual(result["improved"], ["quality", "model_bytes"])
        self.assertEqual(result["unresolved"], ["latency_ms"])
        self.assertEqual(
            resources.pareto("rmse", 0.8, 1, b, a)["relation"], "dominated"
        )
        self.assertEqual(
            resources.pareto("ndcg@10", 1, 0.8, a, b)["relation"], "tradeoff"
        )
        self.assertEqual(
            resources.pareto("accuracy", 1, 1, a, a)["relation"], "equivalent"
        )
        slow = dict(b, latency_ms=12)
        self.assertEqual(
            resources.pareto("accuracy", 1, 1, a, slow)["regressed"], ["latency_ms"]
        )
        for invalid in (dict(b, batch_size=4), dict(b, latency_ms=float("nan"))):
            with self.assertRaises(ValueError):
                resources.pareto("nll", 1, 1, a, invalid)
