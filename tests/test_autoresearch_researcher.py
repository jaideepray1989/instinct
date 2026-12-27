"""Check the information boundary for adaptive experiment design and plan diagnosis."""

import unittest
from copy import deepcopy
from importlib.util import find_spec
from statistics import mean

from modelgrove import ExperimentMemory
from modelgrove.memory.evidence import Challenge

HAS_ML = all(find_spec(k) for k in ("torch", "numpy", "scipy", "sklearn"))
if HAS_ML:
    from benchmark.autoresearch import challenge, engine, experience
    from benchmark.combined import evidence, researcher


@unittest.skipUnless(HAS_ML, "Requires the CPU benchmark dependencies")
class AdaptiveResearch(unittest.TestCase):
    def setUp(self):
        self.task = engine.TASKS["discovery.dnn.catalog-center"]
        self.run = challenge.start(self.task)

    def add(self, a, b):
        rows = self.run["trials"]
        n = len(rows) + 1
        row = deepcopy(rows[1])
        row.update(
            trial=n,
            hypothesis=f"Candidate {n} with a narrower head",
            candidate={"source": f"architecture {n}"},
        )
        v = row["validation"]
        for trial, delta in zip(v["fits"], (a, b), strict=True):
            trial["score"] += delta
        v["score"] = mean(x["score"] for x in v["fits"])
        row.update(engine.compare(self.task, rows[0]["validation"], v))
        rows.append(row)

    def test_refinement_then_diagnosis(self):
        self.add(0.012, 0.014)
        self.add(-0.002, -0.004)
        p = researcher.state(self.run, through=4)
        self.assertEqual((p["mode"], p["leader"], p["remaining"]), ("refine", 3, 4))
        self.assertEqual(p["beliefs"]["supported"], [3])
        self.assertEqual(p["beliefs"]["contradicted"], [4])
        self.assertFalse(p["offers"] or p["donors"])
        self.assertLess(p["gap_to_margin"], 0)
        self.add(0.014, 0.014)
        self.add(0.014, 0.011)
        q = researcher.state(self.run, through=6)
        self.assertEqual(q["mode"], "diagnose")
        self.assertEqual(q["remaining"], 2)
        self.assertEqual(q["history"][-1]["reference"], 3)
        self.assertTrue(q["external_review"])
        self.assertEqual(p, researcher.state(self.run, through=4))

    def test_aggregate_gain_overstates_seed_agreement(self):
        self.add(0.016, -0.002)
        self.add(-0.002, -0.004)
        p = researcher.state(self.run, through=4)
        self.assertEqual(p["mode"], "verify")
        self.assertEqual(p["beliefs"]["unresolved"], [3])
        self.assertFalse(p["external_review"])
        with self.assertRaises(ValueError):
            researcher.check_pair(
                p,
                trial=3,
                diagnosis="A fragile seed effect",
                contrast="Control the width",
                transfer="Extraneous paper advice",
            )

    def test_two_stalls_and_required_citation(self):
        for n in range(3, 7):
            self.run["trials"].append(
                {
                    "trial": n,
                    "candidate": {"source": str(n)},
                    "hypothesis": "Try a gate",
                    "error": "failed fit",
                }
            )
        self.run["trials"].append(object())
        p = researcher.state(self.run, through=6)
        self.assertEqual((p["mode"], p["stalls"]), ("pivot", 2))
        self.assertEqual(p["beliefs"]["incomplete"], [3, 4, 5, 6])
        self.assertFalse(p["beliefs"]["contradicted"])
        d = {
            "trial": 6,
            "diagnosis": "The new modules exceeded budget.",
            "contrast": "Ablate the factorized projection.",
            "transfer": "No transferable win.",
        }
        self.assertEqual(researcher.check_pair(p, **d), d)
        for args in (
            {"trial": 4},
            {"trial": 7},
            {"diagnosis": ""},
            {"transfer": ""},
            {"contrast": d["diagnosis"]},
        ):
            with self.assertRaises(ValueError):
                researcher.check_pair(p, **(d | args))

    def test_recovery_and_time_boundary(self):
        for a, b in [(-0.01, -0.01), (-0.01, 0.002), (0.01, 0.012), (0.014, 0.013)]:
            self.add(a, b)
        p = researcher.state(self.run, through=6)
        self.assertEqual((p["mode"], p["stalls"]), ("refine", 0))
        with ExperimentMemory() as db:
            db.ingest(experience.records(self.run, study_name="study", through=6))
            with self.assertRaises(ValueError):
                researcher.state(
                    self.run,
                    through=4,
                    memory=db,
                    study_name="study",
                    as_of=db.snapshot(),
                )
        for n in (2, 3, 5, 8):
            with self.assertRaises(ValueError):
                researcher.state(self.run, through=n)

    def test_rank_codes_refer_to_original_options(self):
        d = list("abcde")
        p = evidence.plan(
            task="example",
            family="gr",
            track="quality",
            question="Use causal context only",
            draft=d,
            outcomes=[False, False],
        )
        args = {
            "independent": "31524",
            "diagnosis": "Pool over the most recent context.",
        }
        choice = researcher.plan_order(
            p,
            **args,
            alternatives=["future", "new"],
            review=Challenge("M2", 4, "A more informative contrast."),
        )
        self.assertEqual(choice["order"], ["P3", "P1", "P5", "M2", "P4"])
        request = Challenge("M1", 1, "Causal context may help.")
        choice = researcher.plan_order(p, **args, alternatives=["new"], review=request)
        self.assertEqual(choice["order"], ["P3", "P1", "P5", "P2", "P4"])
        self.assertEqual(choice["basis"], "protected")
        self.assertEqual(p["draft"], d)
        with self.assertRaises(ValueError):
            researcher.plan_order(p, **(args | {"independent": "12341"}))
        with self.assertRaises(ValueError):
            researcher.plan_order(
                p | {"trigger": False}, **args, alternatives=["new"], review=request
            )
