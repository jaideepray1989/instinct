"""Regression tests for the public utility ranker and the study adapter."""

import unittest
from importlib.util import find_spec

from modelgrove.memory.utility_ranker import Application, estimate, rerank, reward

ML = all(find_spec(k) for k in ("torch", "sklearn", "scipy", "numpy"))


class UtilityTest(unittest.TestCase):
    def test_practical_paired_effects(self):
        self.assertEqual(reward([0.1, 0.3], 0.2), 1)
        self.assertEqual(reward([-0.1, -0.3], 0.2), -1)
        self.assertEqual(reward([-0.1, -0.1], 0.2), 0)
        self.assertEqual(reward([-0.1, 0.9], 0.2), 0)
        self.assertIsNone(reward([0.6], 0.1))
        with self.assertRaises(ValueError):
            reward([float("inf"), 1], 1)

    def test_transfer_and_exposures(self):
        data = [
            Application("a", "gr", "position", 1),
            Application("a", "gr", "position", 1),
            Application("b", "slm", "position", -1),
            Application("target", "gr", "position", -1),
            Application("c", "gr", "position", 1, ("TARGET",)),
            Application("d", "gr", "attention", -1),
        ]
        stats = estimate(data, target="target", family="gr", mechanism="position")
        self.assertEqual(
            stats, {"tasks": 2, "local_tasks": 1, "global": 0, "contextual": 0.2}
        )

    def test_shrinkage_and_controls(self):
        opts = [
            {"base": 0.95, "mechanism": "pooling"},
            {"base": 0.94, "mechanism": "position"},
        ]
        events = [Application("a", "gr", "position", 1)]

        def run(policy, **kwargs):
            return rerank(
                opts,
                events,
                policy=policy,
                key="6",
                target="b",
                family="gr",
                seed=19,
                **kwargs,
            )

        self.assertEqual(run("plain"), [])
        self.assertEqual(run("evidence")[0]["index"], 0)
        self.assertEqual(run("global")[0]["index"], 1)
        self.assertAlmostEqual(run("global")[0]["utility"], 0.2)
        self.assertAlmostEqual(run("contextual")[0]["utility"], 0.36)
        self.assertEqual(run("explore", epsilon=0), run("contextual"))
        self.assertEqual(run("explore", epsilon=1)[0]["index"], 0)
        self.assertEqual(run("shuffled"), run("shuffled"))
        self.assertCountEqual(
            [r["utility"] for r in run("shuffled")],
            [r["utility"] for r in run("contextual")],
        )
        with self.assertRaises(ValueError):
            run("other")


@unittest.skipUnless(ML, "Requires the Discovery CPU environment")
class AdapterTest(unittest.TestCase):
    def test_all_paired_refits(self):
        import json

        from scripts.utility_scorecard import ROOT, summarize

        self.assertEqual(
            summarize(verify=True),
            json.loads((ROOT / "summary.json").read_text(encoding="utf-8")),
        )

    def test_lazy_additive_plans(self):
        from benchmark.combined import utility_ranking as u

        original = ["A", "B", "C", "D", "E"]
        opts = [
            {
                "mechanism": "attention",
                "hypothesis": "Learn attention over items",
                "reason": "Test if recency is more useful than mean pooling.",
            }
        ]

        def pick(prior, mode="quality"):
            return u.plan(
                u.Snapshot(),
                task="example",
                family="gr",
                question="recommend items with attention",
                draft=original,
                choices=opts,
                track=mode,
                earlier_hits=prior,
                policy="global",
                seed=89,
            )

        self.assertFalse(pick([False, True, False])["trigger"])
        self.assertEqual(
            pick([False, False])["selected"], original + [opts[0]["hypothesis"]]
        )
        self.assertEqual(
            pick([False, False], "performance")["ranking"][0]["utility"], 0
        )
        self.assertEqual(len(original), 5)

    def test_ledger_credit_and_time_cut(self):
        import json
        from dataclasses import replace

        from benchmark.autoresearch.discovery_replay import RESULTS
        from benchmark.combined import utility_ranking as u
        from modelgrove import ExperimentMemory

        with (RESULTS / "sessions.jsonl").open() as f:
            run = json.loads(next(f))["independent"]
        rows = list(u.experience.records(run, study_name="demo", through=4))
        # Synthetic attribution metadata on a released pair to test grouping.
        rows = [
            replace(
                t,
                config={
                    **t.config,
                    "mechanism": "pooling",
                    "applied": "item" if t.step == 4 else None,
                },
            )
            for t in rows
        ]
        with ExperimentMemory() as ledger:
            cut = ledger.ingest(rows[:-1])["snapshot"]
            self.assertFalse(u.snapshot(ledger, study="demo", as_of=cut).applications)
            ledger.add(rows[-1])
            self.assertFalse(u.snapshot(ledger, study="demo", as_of=cut).applications)
            full = u.snapshot(ledger, study="demo", as_of=ledger.snapshot())
            self.assertEqual(len(full.applications), 1)
            self.assertFalse(
                u.snapshot(
                    ledger, study="unrelated", as_of=ledger.snapshot()
                ).applications
            )
            with self.assertRaises(ValueError):
                u.snapshot(ledger, study="demo", as_of=ledger.snapshot() + 1)
