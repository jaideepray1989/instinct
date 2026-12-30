"""Validate the public routing ledgers and task-level decision rule."""

import csv
from pathlib import Path
from shutil import copy
from tempfile import TemporaryDirectory
from unittest import TestCase

from examples.researchers.results.routing import verify


class RoutingResults(TestCase):
    def test_rebuild(self):
        gap, passed = verify.verify()
        self.assertAlmostEqual(gap, -0.00019710948745804967, delta=1e-12)
        self.assertFalse(passed)
        tables = verify.calculate()
        self.assertEqual(
            {name: len(rows) for name, rows in tables.items()},
            {"pairs": 42, "tasks": 14, "groups": 6, "omit": 14},
        )
        groups = {r["group"]: r for r in tables["groups"]}
        self.assertEqual(set(groups), {"all", "dnn", "gr", "draw1", "draw2", "draw3"})
        self.assertAlmostEqual(groups["all"]["max"], 0.8938255080607327)
        self.assertAlmostEqual(groups["all"]["vote_gap"], -4.061590074967637e-05)
        self.assertEqual(groups["all"]["vote_gap_wtl"], "0/10/4")
        self.assertEqual(groups["all"]["adaptive_gap_wtl"], "1/6/7")
        self.assertEqual(groups["all"]["fixed_gap_wtl"], "1/5/8")
        self.assertAlmostEqual(
            groups["all"]["K_adaptive"], 0.8937904395317794, delta=1e-12
        )
        self.assertAlmostEqual(
            groups["all"]["N_fixed"], 0.8940105149096843, delta=1e-12
        )
        self.assertGreater(groups["draw1"]["adaptive_gap"], 0)
        self.assertTrue(all(row["adaptive_gap"] < 0 for row in tables["omit"]))
        for name, row in groups.items():
            counts = [int(x) for x in row["adaptive_gap_wtl"].split("/")]
            self.assertEqual(sum(counts), 7 if name in ("dnn", "gr") else 14)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            copy(verify.ROOT / "outcomes.csv", path)
            verify.write(path, path)
            self.assertEqual(verify.verify(path), (gap, passed))

    def test_decision_uses_tasks_and_families(self):
        # Nine non-tied tasks suffice. Draws need not all be positive.
        results = {
            "tasks": [{"adaptive_gap": 0.01 if i < 9 else 0.0} for i in range(14)],
            "groups": [
                {
                    "group": g,
                    "adaptive_gap": 0.01,
                    "K_vs_max": 0.01,
                    "K_vs_N_vote": 0.01,
                    "K_vs_K_vote": 0.01,
                    "K_vs_fixed": 0.01,
                }
                for g in ("all", "dnn", "gr")
            ]
            + [{"group": "draw1", "adaptive_gap": -0.01}],
            "omit": [{"adaptive_gap": 0.01} for _ in range(14)],
        }
        self.assertTrue(verify.advance(results))
        for which, index, field in [
            ("tasks", 8, "adaptive_gap"),
            ("groups", 0, "K_vs_max"),
            ("groups", 1, "K_vs_N_vote"),
            ("groups", 2, "K_vs_K_vote"),
            ("groups", 2, "K_vs_fixed"),
            ("groups", 1, "adaptive_gap"),
            ("omit", 13, "adaptive_gap"),
        ]:
            with self.subTest(which=which, field=field):
                row = results[which][index]
                row[field] = 1e-12
                self.assertFalse(verify.advance(results))
                row[field] = 0.01

    def test_timeout_keeps_both_previous_seeds(self):
        prior = "4", (0.8, 0.9)
        row = {
            "error": "TimeoutError: CPU limit",
            "seed_1": "",
            "seed_2": "",
            "seconds": "",
            "retained_1": "0.8",
            "retained_2": "0.9",
            "edit": "4",
        }
        self.assertAlmostEqual(verify._selected(row, prior), 0.85)
        for field, value in [
            ("edit", "6"),
            ("seed_2", "0.9"),
            ("seconds", "5"),
            ("retained_1", "0.85"),
            ("error", "other"),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify._selected({**row, field: value}, prior)

    def test_corruption(self):
        for name, field, value in [
            ("outcomes", "arm", "other"),
            ("outcomes", "mode", "other"),
            ("outcomes", "component", "backup"),
            ("outcomes", "rank", "3"),
            ("outcomes", "record", "unrelated"),
            ("outcomes", "source", "substituted"),
            ("outcomes", "params", "1"),
            ("outcomes", "seconds", "inf"),
            ("outcomes", "seed_1", "nan"),
            ("outcomes", "retained_2", "0"),
            ("outcomes", "edit", "7"),
            ("pairs", "N_fixed", "1"),
            ("tasks", "adaptive_gap", "0.1"),
            ("groups", "K_vs_fixed_wtl", "0/0/0"),
            ("omit", "omitted", "unknown"),
        ]:
            with self.subTest(file=name, field=field), TemporaryDirectory() as tmp:
                path = Path(tmp)
                for f in verify.ROOT.glob("*.csv"):
                    copy(f, path)
                target = path / f"{name}.csv"
                with target.open(encoding="utf-8", newline="") as f:
                    rows = list(csv.DictReader(f))
                rows[0][field] = value
                with target.open("w", encoding="utf-8", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                with self.assertRaises(ValueError):
                    verify.verify(path)
