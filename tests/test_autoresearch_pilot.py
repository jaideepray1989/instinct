"""Replay published compression pilot decisions without the retired test pack."""

import json
import unittest
from importlib.util import find_spec
from itertools import product
from pathlib import Path

HAS_ML = all(find_spec(name) for name in ("torch", "numpy", "sklearn", "scipy"))
if HAS_ML:
    from benchmark.autoresearch import baselines, engine, plateau, scoring, study

ROOT = (
    Path(__file__).resolve().parents[1]
    / "benchmark/autoresearch/results/compression-pilot"
)
RECEIPT = "189c64ee0374520ff996a2f8c42b581170575791a4b0f361ab997ca90ae80d5e"
PACK = "1b646d29689864337b3010f4adf99aad945fab51d338de10cf75804e62eb7f25"


def rows(name):
    return list(map(json.loads, (ROOT / name).read_text(encoding="utf-8").splitlines()))


@unittest.skipUnless(HAS_ML, "Requires the optional PyTorch environment")
class CompressionPilot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = json.loads((ROOT / "plan.json").read_text(encoding="utf-8"))
        cls.sessions = rows("search.jsonl")
        cls.refits = rows("refits.jsonl")

    def test_frozen_plan_and_summary(self):
        plan = self.plan
        self.assertTrue(plan["plateau"])
        self.assertEqual(len(self.sessions), 60)
        self.assertEqual(study.digest(self.sessions), RECEIPT)
        keys = list(product(plan["tasks"], plan["seeds"], plan["policies"]))
        for records in (self.sessions, self.refits):
            self.assertEqual(
                [(r["task"], r["seed"], r["policy"]) for r in records], keys
            )
        comparison = baselines.summarize(
            self.refits, plan["policies"], plan["tasks"], plan["seeds"]
        )
        summary = json.loads((ROOT / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary, {**plan, "receipt": RECEIPT, **comparison})

    def test_locked_decisions_and_assessments(self):
        references = {}
        for session, refit in zip(self.sessions, self.refits, strict=True):
            run = session["run"]
            score = refit["score"]
            task = study.check_lock(run)
            prefix = plateau.check_prefix(run)
            prior = prefix["lock"]["selected"]
            selected = run["lock"]["selected"]
            self.assertEqual(session["task"], task.id)
            self.assertEqual(score["task"], task.id)
            self.assertEqual(score["pack"], PACK)
            self.assertEqual(score["commitment"], run["commitment"])
            self.assertEqual(score["selected"], selected)
            self.assertEqual(selected, run["lock"]["validation_best"])
            self.assertEqual(run["scoring"], scoring.RULE_ID)
            self.assertEqual(score["track"], "perf")
            old = score["plateau"]
            self.assertEqual(old["incumbent"], prior)
            reference = score["baseline"], old["incumbent_scores"]
            self.assertEqual(references.setdefault(task.id, reference), reference)
            for index, count in [
                (1, score["baseline_size"]),
                (prior, old["incumbent_size"]),
                (selected, score["final_size"]),
            ]:
                val = run["trials"][index - 1]["validation"]
                self.assertEqual(count, val["parameters"] + val["buffers"])
            assessment = scoring.assess(
                task, run, score, prior, old["incumbent_scores"], old["incumbent_size"]
            )
            for key, value in assessment.items():
                recorded = score["assessment"][key]
                if key == "paired_quality_interval":
                    for a, b in zip(value, recorded, strict=True):
                        self.assertAlmostEqual(a, b)
                else:
                    self.assertEqual(recorded, value)
            self.assertEqual(old["test_delta"], assessment["delta"])
            self.assertEqual(old["confirmed"], assessment["confirmed"])
            if session["policy"] == "no-change":
                self.assertEqual(len(run["trials"]), plateau.PREFIX)
                self.assertEqual(selected, prior)
                self.assertEqual(score["final"], old["incumbent_scores"])
                self.assertFalse(assessment["confirmed"])
            else:
                self.assertEqual(len(run["trials"]), engine.BUDGET)
