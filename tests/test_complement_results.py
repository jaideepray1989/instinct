"""Regression checks for the matched Max comparison and residual diagnostics."""

import csv
from pathlib import Path
from shutil import copy
from statistics import mean
from tempfile import TemporaryDirectory
from unittest import TestCase

from examples.researchers.results.complement import verify


class ComplementResults(TestCase):
    def test_public_tables(self):
        groups = verify.calculate()
        self.assertEqual(len(groups["pairs"]), 42)
        self.assertEqual(len(groups["tasks"]), 14)
        self.assertEqual(len(groups["omit"]), 14)
        overall = groups["groups"][0]
        delta, passed = verify.verify()
        self.assertEqual(passed, verify.advance(groups))
        self.assertAlmostEqual(delta, overall["K"] - overall["N"])
        for key in verify.DIAGNOSTICS:
            self.assertAlmostEqual(overall[key], mean(p[key] for p in groups["pairs"]))
        for pair in groups["pairs"]:
            self.assertIn(pair["best_residual_rank"], range(1, 25))
            self.assertTrue(0 <= pair["concordance"] <= 1)
            for key in ("proxy_top", "residual_mean"):
                self.assertGreaterEqual(pair[key] + verify.EPS, pair["through_five"])
                self.assertLessEqual(pair[key], pair["ceiling"] + verify.EPS)
            for arm in "UK":
                self.assertIn(pair[arm + "_rank"], range(25))
                self.assertAlmostEqual(
                    pair[arm + "_outside"] + pair[arm + "_vote"],
                    pair["ceiling"] - pair[arm],
                )

    def test_signal_ties_and_abstention(self):
        # The first two models tie on signal. The first beats the second on raw
        # validation, while the remaining 22 share one higher raw score.
        blocks = [f"B{i:02}" for i in range(24)]
        profile = {
            b: {"signal": str(int(i < 2)), "novelty": "0.75", "rank": str(i + 1)}
            for i, b in enumerate(blocks)
        }
        scores = {
            b: {"raw": str(x), "retained": str(max(0.5, x))}
            for b, x in zip(blocks, [0.3, 0.2] + [0.6] * 22, strict=True)
        }
        choices = {"U": {"block": ""}, "K": {"block": blocks[7]}}
        result = verify.diagnostics(profile, scores, choices)
        self.assertEqual(result["best_residual_rank"], 3)
        self.assertEqual(result["proxy_top"], 0.5)
        self.assertAlmostEqual(result["residual_mean"], (1 + 22 * 0.6) / 24)
        self.assertAlmostEqual(result["concordance"], 0.5 / 45)
        self.assertEqual((result["U_rank"], result["K_rank"]), (0, 8))
        profile[blocks[0]]["rank"] = "2"
        profile[blocks[1]]["rank"] = "1"
        with self.assertRaises(ValueError):
            verify.diagnostics(profile, scores, choices)

    def test_advancement_needs_breadth_and_positive_omissions(self):
        results = {
            "groups": [{"K_vs_" + a: 0.01 for a in verify.CONTROLS} for _ in range(3)],
            "tasks": [{"K_vs_N": 0.01 if i < 9 else 0} for i in range(14)],
            "omit": [{"K_vs_N": 0.01} for _ in range(14)],
        }
        self.assertTrue(verify.advance(results))
        for table, key in (
            ("groups", "K_vs_M"),
            ("groups", "K_vs_K0"),
            ("tasks", "K_vs_N"),
            ("omit", "K_vs_N"),
        ):
            row = results[table][2]
            row[key] = verify.EPS
            self.assertFalse(verify.advance(results))
            row[key] = 0.01

    def test_corrupt_ledger(self):
        for name, key, bad in (
            ("profiles", "signal", "nan"),
            ("profiles", "novelty", "1.1"),
            ("profiles", "rank", "25"),
            ("profiles", "block", "unknown"),
            ("choices", "backup", "a" * 64),
            ("runs", "score_2", "-1"),
            ("pairs", "concordance", "-1"),
            ("groups", "K_vs_K0", "nan"),
            ("omit", "K_vs_N", "nan"),
        ):
            with self.subTest(name=name, field=key), TemporaryDirectory() as folder:
                root = Path(folder)
                for path in verify.ROOT.glob("*.csv"):
                    copy(path, root)
                target = root / (name + ".csv")
                with target.open(encoding="utf-8", newline="") as f:
                    rows = list(csv.DictReader(f))
                self.assertNotEqual(rows[0][key], bad)
                rows[0][key] = bad
                with target.open("w", encoding="utf-8", newline="") as f:
                    writer = csv.DictWriter(f, list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                with self.assertRaises(ValueError):
                    verify.verify(root)
