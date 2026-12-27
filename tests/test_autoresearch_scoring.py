"""Sign, minimum effect, uncertainty and dual-reference compression regressions."""

import unittest
from importlib.util import find_spec
from unittest.mock import patch

HAS_ML = all(find_spec(package) for package in ("torch", "numpy", "sklearn", "scipy"))
if HAS_ML:
    from benchmark.autoresearch import engine, plateau, scoring, study


@unittest.skipUnless(HAS_ML, "Requires the optional PyTorch environment")
class Scoring(unittest.TestCase):
    def assess(self, key, starter, incumbent, val, ref, final):
        task = engine.TASKS[key]
        rows = [
            {"validation": scoring.measurement([value], size)}
            for value, size in zip(
                (starter, incumbent, val), (2000, 1000, 400), strict=True
            )
        ]
        run = {"trials": rows, "lock": {"selected": 3}}
        result = {
            "baseline": [starter] * 3,
            "baseline_size": 2000,
            "final": final,
            "final_size": 400,
        }
        return scoring.assess(task, run, result, 2, [ref] * 3, 1000)

    def test_size_credit_cannot_erase_the_incumbents_quality_gain(self):
        for key, starter, prior, candidate, old, new in (
            ("plateau.gr.household", 0.35901, 0.8684, 0.7093, 0.72246, 0.38519),
            (
                "plateau.temporal.motor-inertia",
                0.22654,
                0.10964,
                0.20377,
                0.10131,
                0.19046,
            ),
        ):
            for val, refit in [(prior, new), (candidate, old), (candidate, new)]:
                a = self.assess(key, starter, prior, val, old, [refit] * 3)
                self.assertTrue(a["quality_gates"]["test_starter"])
                self.assertEqual(
                    a["quality_gates"]["validation_incumbent"], val == prior
                )
                self.assertEqual(a["quality_gates"]["test_incumbent"], refit == old)
                self.assertIsNone(a["delta"])
                self.assertFalse(a["confirmed"])
            ok = self.assess(key, starter, prior, prior, old, [old] * 3)
            self.assertEqual(ok["delta"], 0.3)
            self.assertTrue(ok["supported"])

    def test_validation_gate_blocks_selection(self):
        task = engine.TASKS["plateau.temporal.motor-inertia"]
        run = plateau.resume(task)
        with patch.object(
            study, "evaluate", return_value=scoring.measurement([0.20377], 361)
        ):
            row = study.attempt(
                run, {"config": {"test": "smaller"}}, "Compress the model"
            )
        self.assertFalse(row["eligible"])
        self.assertIsNone(row["gain"])
        with self.assertRaises(ValueError):
            study.lock(run, 5)

    def test_both_splits_and_seed_majority_required(self):
        def assess(val, final):
            return self.assess("search.dnn.ad-fields", 1.0, 0.5, val, 0.5, final)

        self.assertFalse(assess(0.49999, [0.4] * 3)["confirmed"])
        self.assertFalse(assess(0.4, [0.49999] * 3)["confirmed"])
        self.assertFalse(assess(0.4, [0.1, 0.51, 0.51])["confirmed"])
        noisy = assess(0.4, [0.1, 0.45, 0.51])
        self.assertTrue(noisy["confirmed"])
        self.assertFalse(noisy["supported"])
        self.assertTrue(assess(0.4, [0.45] * 3)["supported"])
        with self.assertRaises(ValueError):
            scoring.paired_interval([0.5])
        with self.assertRaises(ValueError):
            scoring.paired_interval([1, float("nan")])

    def test_starter_is_still_required(self):
        a = self.assess("plateau.gr.household", 0.8, 0.785, 0.77, 0.785, [0.77] * 3)
        self.assertTrue(a["quality_gates"]["test_incumbent"])
        self.assertFalse(a["quality_gates"]["test_starter"])
        self.assertFalse(a["eligible"])
