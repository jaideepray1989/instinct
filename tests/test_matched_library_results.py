"""Regression and mutation tests for the paired architecture ablation."""

import csv
from pathlib import Path
from shutil import copy
from tempfile import TemporaryDirectory
from unittest import TestCase

from examples.researchers.results.matched_library import verify


class MatchedStudy(TestCase):
    def test_replay(self):
        delta, advance = verify.verify()
        self.assertFalse(advance)
        self.assertAlmostEqual(delta, -0.0001081861082244501, delta=1e-12)
        results = verify.calculate()
        self.assertEqual(len(results["pairs"]), 42)
        self.assertEqual(len(results["tasks"]), 14)
        self.assertTrue(all(z["K_vs_U"] < 0 for z in results["omit"]))
        all_rows = results["groups"][0]
        self.assertEqual(
            [all_rows["changed_" + k] for k in verify.CHANGES], [16, 16, 16, 16, 6, 6]
        )
        self.assertEqual(all_rows["K_vs_U_wtl"], "0/11/3")
        self.assertEqual(sum(abs(p["K_vs_U"]) > 1e-12 for p in results["tasks"]), 3)
        self.assertEqual(sum(p["changed_block"] > 0 for p in results["tasks"]), 7)

    def test_bad_rows(self):
        for f, field, value in [
            ("runs", "seed_2", "nan"),
            ("runs", "score_1", "0"),
            ("runs", "sixth", "b" * 64),
            ("runs", "edit", "12"),
            ("runs", "cached", "0"),
            ("choices", "winner", "bad"),
            ("choices", "anchor", "dcn"),
            ("choices", "screen", ""),
            ("choices", "review", "corrupt"),
            ("choices", "block", "outside"),
            ("choices", "backup", "f" * 64),
            ("groups", "changed_final", "0"),
            ("omit", "K_vs_U", "1"),
            ("pairs", "U", "0"),
            ("tasks", "task", "excluded"),
        ]:
            with TemporaryDirectory() as dest, self.subTest(file=f, field=field):
                root = Path(dest)
                for x in verify.ROOT.glob("*.csv"):
                    copy(x, root)
                target = root / (f + ".csv")
                with target.open(encoding="utf-8", newline="") as stream:
                    rows = list(csv.DictReader(stream))
                self.assertNotEqual(rows[0][field], value)
                rows[0][field] = value
                with target.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(
                        stream, fieldnames=list(rows[0]), lineterminator="\n"
                    )
                    writer.writeheader()
                    writer.writerows(rows)
                with self.assertRaises(ValueError):
                    verify.verify(root)
