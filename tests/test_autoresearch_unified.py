"""Locked comparison, intervention choice and all-edit credit assignment."""

import json
import unittest
from importlib.util import find_spec

from modelgrove.memory.unified import select
from modelgrove.memory.utility_ranker import Application

ML = all(find_spec(k) for k in ("torch", "sklearn", "scipy", "numpy"))


def choose(advantage, policy="unified", seed=12, history=()):
    return select(
        {"mechanism": "pooling", "base": 0.3},
        [{"mechanism": "attention", "base": 0.3 + advantage}],
        history,
        target="ranking",
        family="gr",
        seed=seed,
        key="T4",
        policy=policy,
    )


class UnifiedTest(unittest.TestCase):
    def test_keep_or_replace(self):
        self.assertIsNone(choose(0)["picked"])
        self.assertIsNone(choose(-0.01)["picked"])
        self.assertEqual(choose(0.01)["picked"], 0)
        self.assertIsNone(choose(0.01, "uncertainty")["picked"])
        self.assertEqual(choose(0.20, "uncertainty")["picked"], 0)
        with self.assertRaises(ValueError):
            choose(0.1, "unknown")

    def test_donors_and_uncertainty(self):
        records = [Application("source", "gr", "pooling", 1)]
        self.assertIsNone(choose(0.01, history=records)["picked"])
        neutral = [Application(str(i), "gr", "pooling", 0) for i in range(10)]
        self.assertIsNone(choose(0.15, "uncertainty")["picked"])
        self.assertEqual(choose(0.15, "uncertainty", history=neutral)["picked"], 0)
        self.assertIsNone(
            choose(0.15, "uncertainty", history=neutral[:1] * 10)["picked"]
        )
        self.assertEqual(
            choose(
                0.01,
                history=[
                    Application("ranking", "gr", "pooling", 1),
                    Application("other", "gr", "pooling", 1, ("RANKING",)),
                ],
            )["picked"],
            0,
        )

    def test_explore_only_near_ties(self):
        outcomes = set()
        for seed in range(60):
            attempt = choose(-0.01, "exploration", seed)
            outcomes.add(attempt["basis"])
            self.assertEqual(attempt, choose(-0.01, "exploration", seed))
            self.assertIsNone(choose(-0.25, "exploration", seed)["picked"])
            self.assertEqual(choose(0.25, "exploration", seed)["basis"], "replace")
        self.assertEqual(outcomes, {"keep", "explore"})


@unittest.skipUnless(ML, "Requires the Discovery CPU environment")
class UnifiedBenchmark(unittest.TestCase):
    def test_archived_sessions(self):
        from scripts.unified_scorecard import ROOT, summarize

        self.assertEqual(
            summarize(verify=True), json.loads((ROOT / "summary.json").read_text())
        )

    def test_credit_all_is_opt_in(self):
        from benchmark.autoresearch.discovery_replay import RESULTS
        from benchmark.combined import utility_ranking as u
        from modelgrove import ExperimentMemory

        with (RESULTS / "sessions.jsonl").open() as handle:
            run = json.loads(next(handle))["independent"]
        from dataclasses import replace

        # A released two-edit prefix supplies paired validation measures.
        rows = [
            replace(row, config={**row.config, "mechanism": "pooling", "applied": None})
            for row in u.experience.records(run, study_name="comparison", through=4)
        ]
        with ExperimentMemory() as ledger:
            cut = ledger.ingest(rows)["snapshot"]
            self.assertFalse(
                u.snapshot(ledger, study="comparison", as_of=cut).applications
            )
            outcomes = u.snapshot(
                ledger, study="comparison", as_of=cut, credit_all=True
            )
            self.assertEqual(len(outcomes.applications), 2)
            self.assertFalse(
                u.snapshot(
                    ledger, study="comparison", as_of=0, credit_all=True
                ).applications
            )

    def test_protect_originals_and_return_unscreened_indices(self):
        from benchmark.combined import unified as u
        from benchmark.combined.utility_ranking import Snapshot

        original = {
            "hypothesis": "Keep original",
            "reason": "Use the original independent approach.",
            "mechanism": "unknown",
        }
        alt = {
            "hypothesis": "Model dependencies via attention",
            "reason": "Test whether early and late items interact.",
            "mechanism": "attention",
        }
        draft = ["A", "B", "C", "D", original["hypothesis"]]
        blocked = dict(alt, hypothesis="A")
        result = u.plan(
            Snapshot(),
            task="demo",
            family="gr",
            question="recommend with attention",
            draft=draft,
            original=original,
            choices=[blocked, alt],
            track="quality",
            policy="unified",
            seed=11,
        )
        self.assertEqual(result["picked"], 1)
        self.assertEqual(result["fixed"], draft[:4] + [alt["hypothesis"]])
        self.assertEqual(result["expanded"], draft + [alt["hypothesis"]])
        self.assertEqual(draft[-1], original["hypothesis"])
        result = u.choose(
            Snapshot(),
            task="demo",
            family="gr",
            question="recommend with attention",
            draft=draft,
            original=original,
            choices=[alt],
            caution={"attention"},
            policy="exploration",
            seed=100,
            key="plan",
        )
        self.assertIsNone(result["picked"])
