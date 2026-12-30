"""Check the historical public menus, including the abstention and both seeds."""

import csv
from pathlib import Path
from shutil import copy
from tempfile import TemporaryDirectory
from unittest import TestCase

from examples.researchers.results.agreement import verify


class AgreementResults(TestCase):
    def test_all_options(self):
        diff, advance = verify.verify()
        self.assertAlmostEqual(diff, -0.0000678144528470106)
        self.assertFalse(advance)
        rows = verify.calculate()["menus"]
        for a, n, b, p in [("K", 7, 14, 1), ("N", 2, 23, 4)]:
            arm = [r for r in rows if r["arm"] == a]
            self.assertEqual(len(arm), 42)
            self.assertEqual(sum(r["changed"] for r in arm), n)
            self.assertEqual(sum(r["better_available"] for r in arm), b)
            self.assertEqual(sum(r["better_picked"] for r in arm), p)
        self.assertEqual(sum(r["menu"] == 1 for r in rows), 1)

    def test_edits_are_detected(self):
        for name, col, value in [
            ("options", "program", "different"),
            ("options", "vote", "0"),
            ("options", "rule", "9"),
            ("options", "seed_1", "-1"),
            ("options", "measurement", "fit on test"),
            ("profiles", "ndcg", "1.4"),
            ("profiles", "alignment", "nan"),
            ("profiles", "init", "999"),
            ("menus", "ceiling", "0"),
            ("pairs", "K_change", "1"),
            ("tasks", "best_gap", "2"),
            ("groups", "vote_gap_wtl", "0/0/0"),
            ("omit", "rule_gap", "-1"),
            ("draws", "max", "0"),
        ]:
            with self.subTest(name=name, col=col), TemporaryDirectory() as tmp:
                path = Path(tmp)
                for f in verify.ROOT.glob("*.csv"):
                    copy(f, path / f.name)
                target = path / (name + ".csv")
                with target.open(encoding="utf-8", newline="") as f:
                    rows = list(csv.DictReader(f))
                rows[0][col] = value
                with target.open("w", encoding="utf-8", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                with self.assertRaises(ValueError):
                    verify.verify(path)
