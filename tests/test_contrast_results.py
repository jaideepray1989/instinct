"""Coverage, source attribution and paired sensitivity of the two-paper comparison."""

import csv
from pathlib import Path
from shutil import copy
from tempfile import TemporaryDirectory
from unittest import TestCase

from examples.researchers.results.contrast_ranked import verify


class ContrastResults(TestCase):
    def test_recompute(self):
        gain, advance = verify.verify()
        self.assertAlmostEqual(gain, -4.061590074967637e-05)
        self.assertIs(advance, False)
        self.assertAlmostEqual(verify.veto_ceiling(), 0.8938363080499658)

    def test_reject_edits(self):
        for name, col, value in [
            ("evidence", "record", "replaced"),
            ("evidence", "url", "https://example.org/forged"),
            ("evidence", "operator", "Unrelated computation."),
            ("evidence", "trained", "9"),
            ("backup", "program", "substitution"),
            ("attempts", "program", "other"),
            ("paired", "both_up_vs_backup", "8"),
            ("families", "wins", "99"),
            ("omit", "vs_backup", "1.1"),
            ("omit", "omitted", "new"),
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
