"""Offline checks for objective isolation, memory, scoring, and release integrity."""

import copy
import csv
import importlib.util
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from benchmark.tradeoffs import (
    custom,
    data,
    delivery,
    experiment,
    groups,
    metrics,
    news,
    policy,
    report,
    retail,
)
from benchmark.tradeoffs.__main__ import RESULTS
from benchmark.tradeoffs.suite import (
    DRAWS,
    EDITS,
    MIXES,
    PREFERENCES,
    SETTINGS,
    SOURCES,
    TASKS,
)

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_TORCH = HAS_NUMPY and importlib.util.find_spec("torch") is not None


class Protocol(unittest.TestCase):
    def test_task_pairs(self):
        self.assertEqual(len({t.name for t in TASKS}), 24)
        self.assertEqual(len(SOURCES), 5)
        self.assertEqual(
            len({(t.domain, frozenset(t.columns)) for t in TASKS}), len(TASKS)
        )
        self.assertEqual(SETTINGS["gallery"].source, SETTINGS["feed"].source)
        self.assertEqual(len(data.FILES), 17)
        for name, (dataset, sha) in data.FILES.items():
            self.assertIn(data.REVISIONS[dataset], data.source_url(name))
            self.assertEqual(len(sha), 64)
        self.assertEqual(sum(t.nested for t in TASKS), 2)
        for task in TASKS:
            self.assertEqual("conditional" in policy.available(task), task.nested)
            self.assertNotEqual(*task.columns)

    def test_disagreement_coverage(self):
        with (RESULTS / "conflicts.csv").open(encoding="utf-8") as stream:
            records = list(csv.DictReader(stream))
        self.assertEqual(len(records), 3 * len(TASKS))
        index = {(r["task"], r["split"]): r for r in records}
        for task in TASKS:
            for split in data.PARTS:
                r = index[task.name, split]
                self.assertTrue(0 <= int(r["conflicting"]) <= int(r["slates"]))
                if split == "train" and task.domain in ("news", "delivery", "retail"):
                    self.assertGreaterEqual(
                        int(r["conflicting"]) / int(r["slates"]), 0.1
                    )

    def test_news_replies_follow_visible_parents_and_close_at_24_hours(self):
        counts = news.discussion(
            {1: (0, "author"), 2: (10, "other")},
            [
                (3, 1, 10, "author"),
                (4, 1, 12, ""),
                (5, 4, 25, "unlinked"),
                (6, 1, 1800, "a"),
                (7, 1, 2100, "a"),
                (8, 6, 3000, "b"),
                (9, 1, 86399, "c"),
                (10, 8, 86400, "d"),
                (11, 2, 86410, "no"),
            ],
        )
        self.assertEqual(counts[1], (2, 2, 0.5))
        self.assertEqual(counts[2], (0, 0, 0))

    def test_delivery_calendar_and_maturity(self):
        at = datetime.fromisoformat
        approval, carrier, arrival, due = map(
            at, ["2018-04-01", "2018-04-03", "2018-04-13T12:00:00", "2018-04-13"]
        )
        y = delivery.delivery_labels(approval, carrier, arrival, due, 2)
        self.assertEqual(y[:2], [False, True])
        self.assertEqual(y[2:], [12.5 / 30, 2 / 10, 10.5 / 30])
        self.assertEqual(delivery.cohort(approval, arrival), "validation")
        self.assertIsNone(delivery.cohort(approval, at("2018-07-01")))
        self.assertIsNone(delivery.cohort(at("2018-01-19"), at("2018-02-11")))
        self.assertIsNone(delivery.cohort(at("2017-12-30"), at("2018-03-01")))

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

    def test_score_checks_lock_before_importing_optional_numpy(self):
        locks, _, _ = report.verify(RESULTS)
        bad = copy.deepcopy(locks)
        bad[0]["locks"]["ranked"][0]["mix"] = -1
        with patch.dict(sys.modules, {"numpy": None}):
            with self.assertRaisesRegex(ValueError, "commitment"):
                experiment.score(Path("."), RESULTS, 1, "incorrect")
            with (
                patch.object(experiment, "read", return_value=bad),
                self.assertRaisesRegex(ValueError, "validation lock"),
            ):
                experiment.score(Path("."), RESULTS, 1, experiment.digest(bad))

    def test_release_and_tampering(self):
        locks, outcomes, audit = report.verify(RESULTS)
        summary, means, intervals = report.results(outcomes, audit)
        self.assertEqual(len(locks), 72)
        self.assertEqual(len(summary), 24)
        settings = report.by_setting(outcomes)
        self.assertEqual(settings.keys(), SETTINGS.keys())
        self.assertEqual(settings["delivery"], report.mean_scores(outcomes[-12:]))
        for arm, value in means.items():
            self.assertAlmostEqual(
                sum(row[arm] for row in settings.values()) / len(SETTINGS), value
            )
        self.assertTrue(
            intervals["ranked"][0]
            <= means["ranked"] - means["plain"]
            <= intervals["ranked"][1]
        )
        # Expansion must preserve the recorded first twelve comparisons.
        original = report.mean_scores(outcomes[:36])
        self.assertAlmostEqual(original["plain"], 49.625, places=3)
        self.assertAlmostEqual(original["ranked"], 49.679, places=3)
        self.assertAlmostEqual(original["guided"], 49.738, places=3)
        self.assertEqual(set(audit["variance"]["ranked"]), set(SOURCES))
        new_sources = ("retail", "news", "delivery")
        added, new_means, new_ci = report.results(outcomes, audit, new_sources)
        self.assertEqual(len(added), 12)
        self.assertEqual(new_means, report.mean_scores(outcomes[36:]))
        with self.assertRaises(ValueError):
            report.results(outcomes, audit, ("retail", "gallery"))
        for arm in ("ranked", "guided"):
            # The two equal-size halves use disjoint source clusters.
            full = report.standard_error(audit, arm)
            old = report.standard_error(audit, arm, ("web", "video"))
            new = report.standard_error(audit, arm, new_sources)
            self.assertAlmostEqual(4 * full**2, old**2 + new**2)
            self.assertAlmostEqual(new_ci[arm][1] - new_ci[arm][0], 3.92 * new)
        self.assertEqual(
            experiment.digest(locks[:36]),
            "e20e50da9e72401436d14270cee6a64822ca7e611bbf585c1ff9eece9986c756",
        )
        self.assertEqual(
            experiment.digest(outcomes[:36]),
            "6a08180a98c04766ff0f5968872113a0b5e83db9782061d025fa31b1b2a324d4",
        )
        for arm in ("ranked", "guided"):
            groups = report.attribution(locks, outcomes, arm)
            self.assertEqual(sum(map(len, groups.values())), 216)
            self.assertAlmostEqual(
                sum(map(sum, groups.values())) / 216, means[arm] - means["plain"]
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

    def test_retail_no_lookahead_or_duplicate_shoppers(self):
        import numpy as np

        items = np.arange(40)
        visits = retail.daily_counts(items, items + 100, np.zeros(len(items)))
        history = [visits] * 14
        today = retail.daily_counts(
            np.repeat(items, 5),
            np.tile([1, 1, 2, 3, 4], len(items)),
            np.tile([0, 0, 0, 1, 2], len(items)),
        )
        x1, y1, c = retail.retail_day(history, visits, 80, 32)
        x2, y2, _ = retail.retail_day(history, today, 80, 32)
        np.testing.assert_array_equal(x1, x2)
        self.assertTrue((c == 80).all())
        np.testing.assert_allclose(y1[..., 3], 0)
        np.testing.assert_allclose(y1[..., 4], np.log(2) / np.log(101))
        np.testing.assert_allclose(y2[..., 0], np.log(3) / np.log(101))
        np.testing.assert_allclose(y2[..., 1:3], np.log(2) / np.log(101))
        np.testing.assert_allclose(y2[..., 4], 0)
        with self.assertRaises(ValueError):
            retail.retail_day(history[1:], visits, 80)

    def test_hour_groups_and_disagreement_under_ties(self):
        import numpy as np

        batch = np.repeat([0, 1, 2], [9, 8, 7])
        x = np.arange(24)[:, None]
        a, _, cluster = groups.time_groups("news", batch, batch, x, x, 123)
        b, _, _ = groups.time_groups("news", batch, batch, x, -x, 123)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(len(np.unique(a)), 16)
        np.testing.assert_array_equal(cluster, [0, 1])
        self.assertTrue((batch[a[:, :, 0]] == cluster[:, None]).all())
        y = np.array([[[1, 0], [0, 1]], [[1, 1], [1, 0]], [[0, 1], [0, 0]]])
        self.assertEqual(groups.disagreements(y), 1)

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
