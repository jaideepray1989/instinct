"""Offline checks for objective isolation, memory, scoring, and release integrity."""

import copy
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmark.tradeoffs import custom, data, experiment, metrics, policy, report
from benchmark.tradeoffs.__main__ import RESULTS
from benchmark.tradeoffs.suite import DRAWS, EDITS, MIXES, PREFERENCES, TASKS

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_TORCH = HAS_NUMPY and importlib.util.find_spec("torch") is not None


class Protocol(unittest.TestCase):
    def test_task_pairs(self):
        self.assertEqual(len({t.name for t in TASKS}), 12)
        self.assertEqual(sum(t.nested for t in TASKS), 2)
        for task in TASKS:
            self.assertEqual("conditional" in policy.available(task), task.nested)
            self.assertNotEqual(*task.columns)

    def test_exact_budget_and_shared_plans(self):
        for task in TASKS[::4]:
            menus, receipt = policy.schedule(task, DRAWS[0])
            self.assertEqual(menus["plain"][:5], menus["ranked"][:5])
            self.assertEqual(menus["plain"][:2], menus["guided"][:2])
            for m in menus["plain"][:2]:
                self.assertIn(m, receipt["question"])
                self.assertNotIn(policy.MECHANISMS[m], receipt["used"])
            self.assertTrue(0 < len(receipt["used"]) <= 4)
            for arm in ("plain", "guided", "ranked"):
                self.assertEqual(len(set(menus[arm])), EDITS)
                self.assertTrue(set(menus[arm]) <= set(policy.available(task)))

    def test_abstain_and_filter_ineligible_funnel(self):
        class Empty:
            def __init__(self, *args):
                pass

            def recall(self, question):
                self.q = question
                return type("Token", (), {"evidence": {"dx-esmm-product": {}}})()

            def reflect(self, token):
                return {
                    "question": self.q,
                    "snapshot": "demo",
                    "check": "verify",
                    "evidence": token.evidence,
                }

        menus, receipt = policy.schedule(TASKS[0], DRAWS[0], Empty)
        self.assertEqual(receipt["used"], [])
        self.assertEqual(menus["plain"], menus["ranked"])
        self.assertEqual(menus["plain"], menus["guided"])

    def test_same_model_and_mix_chosen_before_test(self):
        a = [[70, 70] for _ in MIXES]
        b = [[10 + i * 9, 100 - i * 9] for i in range(len(MIXES))]
        best = metrics.choose(
            [{"model": "a", "validation": a}, {"model": "b", "validation": b}]
        )
        self.assertEqual([v["weight"] for v in best], list(PREFERENCES))
        self.assertEqual([v["model"] for v in best], ["b", "b", "a", "b", "b"])
        self.assertEqual([best[0]["mix"], best[-1]["mix"]], [0, 1])
        with self.assertRaises(ValueError):
            metrics.utility([float("nan"), 0], 0.2)
        with self.assertRaises(ValueError):
            metrics.choose([{"model": "x", "validation": a[:-1]}])

    def test_proposer_sees_only_copies_and_cannot_repeat(self):
        calls = []

        def propose(task, history):
            calls.append(len(history))
            history[0]["validation"][0][0] = 99
            return policy.available(task)[len(history) - 1]

        def evaluate(name):
            return [[34, 56] for _ in MIXES]

        trials, selected = experiment.session(TASKS[0], propose, evaluate)
        self.assertEqual(calls, list(range(1, 7)))
        self.assertEqual(trials[0]["validation"][0], [34, 56])
        self.assertTrue(all(p["model"] == "shared" for p in selected))
        with self.assertRaises(ValueError):
            experiment.session(TASKS[0], lambda *_: "gate", evaluate)
        with self.assertRaises(ValueError):
            experiment.session(TASKS[0], lambda *_: "conditional", evaluate)
        with self.assertRaises(ValueError):
            custom.score_one(Path("."), {"draw": 10}, "changed")

    def test_corrupt_download_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, next(iter(data.FILES)))
            path.write_bytes(b"content")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                data.sources(tmp)

    def test_release_and_tampering(self):
        locks, outcomes, audit = report.verify(RESULTS)
        summary, means, intervals = report.results(outcomes, audit)
        self.assertEqual(len(locks), 36)
        self.assertEqual(len(summary), 12)
        self.assertTrue(
            intervals["ranked"][0]
            <= means["ranked"] - means["plain"]
            <= intervals["ranked"][1]
        )
        self.assertAlmostEqual(means["plain"], 49.625, places=3)
        self.assertAlmostEqual(means["ranked"], 49.679, places=3)
        self.assertAlmostEqual(means["guided"], 49.738, places=3)
        for arm in ("ranked", "guided"):
            groups = report.attribution(locks, outcomes, arm)
            self.assertEqual(sum(map(len, groups.values())), 108)
            self.assertAlmostEqual(
                sum(map(sum, groups.values())) / 108, means[arm] - means["plain"]
            )
        for task in TASKS:
            points = report.operating_points(outcomes, task)
            self.assertEqual(len(points["plain"]), 5)
        bad = copy.deepcopy(locks)
        bad[0]["locks"]["ranked"][0]["mix"] = -1
        with self.assertRaisesRegex(ValueError, "validation lock"):
            experiment.check(bad)
        with self.assertRaisesRegex(ValueError, "commitment"):
            experiment.score(Path("."), RESULTS, 1, "incorrect")
        outcomes[0]["test"]["ranked"][0][0] = -1
        with (
            patch.object(report, "read", side_effect=[locks, outcomes, [audit]]),
            self.assertRaisesRegex(ValueError, "Changed"),
        ):
            report.verify(RESULTS)


@unittest.skipUnless(HAS_NUMPY, "Requires NumPy")
class Slates(unittest.TestCase):
    def test_one_order_two_ideals_and_undefined_slates(self):
        import numpy as np

        gains = np.array([[[1, 0], [0, 1]], [[0, 0], [0, 1]]], dtype=float)
        z = metrics.normalize(
            np.array([[[4, 0], [1, 5]], [[2, 1], [1, 3]]], dtype=float)
        )
        judge = metrics.Evaluate(gains, 1)
        self.assertEqual(judge.count.tolist(), [1, 2])
        self.assertEqual(judge.at(z, 1)[0], [100, 0])
        self.assertEqual(judge.at(z, 0)[0], [0, 100])
        self.assertEqual(judge.at(z, 0.5)[0], [100, 0])
        self.assertTrue(np.allclose(judge.at(z, 0.2)[1].sum(0), 0))
        with self.assertRaises(ValueError):
            metrics.Evaluate(np.zeros_like(gains), 1)

    def test_web_labels_never_inputs(self):
        import numpy as np

        fields = np.ones((1, 5, 136))
        x, y = data.web_features(fields, np.ones((1, 5)))
        fields[..., 131:] = 10
        xx, yy = data.web_features(fields, np.ones((1, 5)) * 2)
        np.testing.assert_array_equal(x, xx)
        self.assertTrue(np.all(yy > y))
        self.assertEqual(x.shape[-1], 131)

    def test_feeds_and_nested_clicks(self):
        import numpy as np

        clicks, long = np.array([0, 1]), np.array([1, 1])
        play, duration, like = (
            np.array([70001, 8000]),
            np.array([60000, 9000]),
            np.array([0, 1]),
        )
        gallery = data.video_gains(0, clicks, long, play, duration, like)
        self.assertEqual(gallery[0].tolist(), [0, 0, 0, 0])
        self.assertTrue((gallery[:, 1] <= gallery[:, 0]).all())
        feed = data.video_gains(1, clicks, long, play, duration, like)
        self.assertEqual(feed[0].tolist(), [1, 1, 1, 0])
        self.assertEqual(feed[1, 1], 0)
        np.testing.assert_array_equal(
            feed, data.video_gains(1, 1 - clicks, long, play, duration, like)
        )

    def test_timestamp_and_user_boundaries(self):
        import numpy as np

        user = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1])
        stamp = np.array([6, 6, 6, 6, 7, 6, 6, 6, 7])
        video = np.array([1, 1, 2, 3, 4, 1, 2, 3, 7])
        picks = data.sample_slates(user, stamp, video, 3, 10, 54)
        self.assertEqual(picks.shape, (2, 3))
        self.assertNotIn(1, picks)
        for group in picks:
            self.assertEqual(len(set(user[group])), 1)
            self.assertEqual(set(stamp[group]), {6})
            self.assertEqual(len(set(video[group])), 3)


@unittest.skipUnless(HAS_TORCH, "Requires the optional PyTorch environment")
class Models(unittest.TestCase):
    def test_trainable_equivariant_and_finite(self):
        import torch

        from benchmark.tradeoffs.models import Ranker

        torch.set_num_threads(1)
        torch.manual_seed(21)
        x = torch.randn(3, 6, 7)
        for architecture in ["shared", *policy.MECHANISMS]:
            with self.subTest(architecture=architecture):
                model = Ranker(7, architecture)
                logits = model(x)
                self.assertEqual(tuple(logits.shape), (3, 6, 2))
                torch.testing.assert_close(logits.flip(1), model(x.flip(1)))
                if architecture == "conditional":
                    self.assertTrue(torch.all(logits[..., 0] >= logits[..., 1]))
                logits.square().mean().backward()
                for p in model.parameters():
                    self.assertIsNotNone(p.grad)
                    self.assertTrue(torch.isfinite(p.grad).all())

    def test_search_and_judge_use_separate_features(self):
        import numpy as np
        import torch

        from benchmark.tradeoffs import models

        torch.set_num_threads(1)
        rng = np.random.default_rng(3)
        with tempfile.TemporaryDirectory() as tmp, patch.object(models, "STEPS", 2):
            root = Path(tmp)
            for split in ("train", "validation", "test"):
                np.savez(
                    root / f"web-{split}.npz",
                    x=rng.normal(size=(10, 7, 6)).astype("float32"),
                    gains=rng.random((10, 7, 4), dtype="float32"),
                    cluster=np.arange(10),
                )
            with patch.object(models, "load_packet", wraps=models.load_packet) as load:
                row, commitment = custom.search_one(
                    root,
                    TASKS[0],
                    DRAWS[0],
                    lambda task, history: policy.available(task)[len(history) - 1],
                )
                self.assertEqual(
                    [c.args[2] for c in load.call_args_list], ["train", "validation"]
                )
                judge = custom.score_one(root, row, commitment)
                self.assertEqual(set(judge["test"]), {"custom", "shared"})
                self.assertEqual(load.call_args.args[2], "test")
