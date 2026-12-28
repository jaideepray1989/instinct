"""Exercise frozen selection and charge every episode to the fitting cap."""

import unittest
from collections import Counter
from importlib.util import find_spec
from itertools import pairwise
from unittest.mock import patch

from benchmark.harness import evolution
from benchmark.harnesses.fit import _mutate, fit

TRAIN = [f"train/{i}" for i in range(9)]
DEV = ["dev/a", "dev/b", "dev/c"]
BANK = {"prompt": ["p0", "p1", "p2"], "tools": ["t0", "t1", "t2"]}
INITIAL = {"prompt": "p0", "tools": "t0"}


class Fit(unittest.TestCase):
    def test_invalid_inputs_before_any_rollout(self):
        for method in ("gepa", "harness2"):
            for train, dev, budget in (
                (TRAIN, DEV + TRAIN[:1], 40),
                (TRAIN * 2, DEV, 40),
                (TRAIN, DEV * 2, 40),
                (TRAIN[:1], DEV, 40),
                (TRAIN, [], 40),
                (TRAIN, DEV, 2),
            ):
                with self.assertRaises(ValueError):
                    fit(method, train, dev, INITIAL, self.fail, BANK, budget, 17)
            missing = {**BANK, "tools": ["t1", "t2"]}
            with self.assertRaises(ValueError):
                fit(method, TRAIN, DEV, INITIAL, self.fail, missing, 40, 17)

    def test_editor_uses_untried_variants_then_evidence_and_parent_score(self):
        bank = BANK["prompt"]
        trials = [(1, 0.1)] * 4
        self.assertEqual(_mutate(bank, "p0", 0.9, trials), 2)
        trials.append((2, 0.0))
        self.assertEqual(_mutate(bank, "p0", 0.9, trials), 1)
        self.assertEqual(_mutate(bank, "p0", 0.0, trials), 2)

    def check_fit(self, method, cost):
        calls = []
        target = {"prompt": "p1", "tools": "t0"}

        def evaluate(key, candidate):
            self.assertIn(key, TRAIN + DEV)
            self.assertEqual(candidate.keys(), BANK.keys())
            for field, value in candidate.items():
                self.assertIn(value, BANK[field])
            calls.append((key, candidate.copy()))
            if key in DEV:
                # The single prompt edit wins on dev. The combined edit wins on train.
                if candidate == target:
                    score = (1.0, 0.75, 0.5)[DEV.index(key)]
                else:
                    score = 0.5 if candidate == INITIAL else 0.25
            else:
                score = sum(candidate[k] != INITIAL[k] for k in BANK) / 2
            candidate.clear()  # The executor cannot rewrite a fitted candidate.
            return score, {"calls": [key]}

        args = (method, TRAIN, DEV, INITIAL, evaluate, BANK)
        result = fit(*args, 67, 17)
        winner, stats = result
        self.assertEqual(winner, target)
        self.assertEqual(stats["best_score"], 0.75)
        self.assertEqual(stats["calls"], len(calls))
        self.assertLessEqual(len(calls), 67)
        self.assertEqual(
            len(calls), cost * stats["iterations"] + len(DEV) * stats["candidates"]
        )
        seen = [key for key, _ in calls if key in TRAIN]
        self.assertGreaterEqual(len(set(seen)), 8)
        validation = [(k, c) for k, c in calls if k in DEV]
        self.assertEqual(len(validation), stats["candidates"] * len(DEV))
        for i in range(0, len(validation), len(DEV)):
            batch = validation[i : i + len(DEV)]
            self.assertCountEqual(batch, [(key, batch[0][1]) for key in DEV])

        curve = stats["curve"]
        self.assertEqual(curve[0], {"calls": len(DEV), "best_score": 0.5})
        self.assertEqual(curve[-1], {"calls": len(calls), "best_score": 0.75})
        for before, after in pairwise(curve):
            self.assertLess(before["calls"], after["calls"])
            self.assertLessEqual(before["best_score"], after["best_score"])

        calls.clear()
        self.assertEqual(fit(*args, 67, 17), result)
        calls.clear()
        frozen, small = fit(*args, 2 * len(DEV) + cost - 1, 17)
        self.assertEqual(frozen, INITIAL)
        self.assertEqual(small["iterations"], 0)
        self.assertEqual(calls, [(key, INITIAL) for key in DEV])

    @unittest.skipUnless(find_spec("gepa"), "Requires GEPA")
    def test_gepa_freezes_one_full_dev_winner(self):
        with patch.object(evolution, "optimize", wraps=evolution.optimize) as upstream:
            self.check_fit("gepa", 4)
            upstream.assert_called()

    @unittest.skipUnless(find_spec("harness2"), "Requires Google Harness²")
    def test_harness2_freezes_one_full_dev_winner(self):
        from benchmark.harness import google

        with patch.object(google, "optimize", wraps=google.optimize) as upstream:
            self.check_fit("harness2", 8)
            upstream.assert_called()

    @unittest.skipUnless(find_spec("harness2"), "Requires Google Harness²")
    def test_harness2_memory_probes_and_composition_are_train_only(self):
        train, dev = TRAIN[:4], DEV[:2]

        def run(prefer_seed):
            calls = []

            def evaluate(key, candidate):
                p, t = candidate["prompt"], candidate["tools"]
                calls.append((key, p, t))
                if key in dev:
                    score = float((candidate == INITIAL) == prefer_seed)
                else:
                    score = ((p != "p0") + (t != "t0")) / 2
                return score, {"calls": [], "value": 1 - score}

            winner, stats = fit("harness2", train, dev, INITIAL, evaluate, BANK, 30, 7)
            self.assertEqual(len(calls), stats["calls"])
            self.assertEqual(stats["iterations"], 2)
            self.assertEqual(winner == INITIAL, prefer_seed)
            self.assertTrue(all(k in dev for k, _, _ in calls[:2] + calls[18:]))
            training = calls[2:18]
            self.assertEqual(
                Counter(k for k, _, _ in training), dict.fromkeys(train, 4)
            )
            # The second round sees the first library lesson and tries fresh
            # edits in both fields. The independent probes may run in parallel.
            for i, offset in enumerate((0, 8), 1):
                expected = [(p, t) for p in ("p0", f"p{i}") for t in ("t0", f"t{i}")]
                batch = training[offset : offset + 8]
                for key in {k for k, _, _ in batch}:
                    self.assertCountEqual(
                        [(p, t) for k, p, t in batch if k == key], expected
                    )
            return sorted(training)

        self.assertEqual(run(True), run(False))
