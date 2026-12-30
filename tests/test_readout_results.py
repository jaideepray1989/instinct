"""Integrity of the paired study, shortlisted menus and the hindsight analysis."""

import csv
from pathlib import Path
from shutil import copy
from tempfile import TemporaryDirectory
from unittest import TestCase

from examples.researchers.results.readout import verify


class ReadoutResults(TestCase):
    def test_audit(self):
        results = verify.calculate()
        self.assertEqual(len(results["tasks"]), 14)
        self.assertEqual(len(results["pairs"]), 42)
        self.assertEqual(len(results["omit"]), 14)
        group = results["groups"][0]
        self.assertEqual(group["changed_block"], 4)
        self.assertEqual(sum(t["changed_block"] > 0 for t in results["tasks"]), 3)
        self.assertEqual(verify.verify(), (group["K_vs_U"], False))
        for p in results["pairs"]:
            for a in "UK":
                self.assertGreaterEqual(p[a + "_menu"], p["backup"])
                self.assertGreaterEqual(p[a + "_menu"], p[a])
                self.assertGreaterEqual(p["ceiling"], p[a + "_menu"])
                self.assertAlmostEqual(
                    p["room_" + a], p[a + "_outside"] + p[a + "_vote"], delta=1e-12
                )

    def test_corrupt_evidence_and_forks(self):
        for name, key, value in (
            ("profiles", "priority", "nan"),
            ("profiles", "block", "B0000000000"),
            ("census", "retained_1", "-1"),
            ("census", "leader", "7"),
            ("census", "block", "unknown"),
            ("census", "program", "e" * 64),
            ("census", "raw", "0"),
            ("choices", "backup", "c" * 64),
            ("groups", "K_menu", "0"),
            ("tasks", "room_U0", "0.123456789"),
            ("pairs", "best_mode", "bogus"),
            ("omit", "K_vs_M", "nan"),
        ):
            with self.subTest(name=name, key=key), TemporaryDirectory() as d:
                root = Path(d)
                for file in verify.ROOT.glob("*.csv"):
                    copy(file, root)
                p = root / (name + ".csv")
                with p.open(encoding="utf-8", newline="") as f:
                    rows = list(csv.DictReader(f))
                self.assertIn(key, rows[0])
                self.assertNotEqual(rows[0][key], value)
                rows[0][key] = value
                with p.open("w", encoding="utf-8", newline="") as f:
                    writer = csv.DictWriter(f, list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                with self.assertRaises(ValueError):
                    verify.verify(root)
