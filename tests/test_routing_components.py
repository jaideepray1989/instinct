"""Check both components, contributor identities and gate invariants."""

from pathlib import Path
from shutil import copy
from tempfile import TemporaryDirectory
from unittest import TestCase

from examples.researchers.results.routing.components import ROOT, audit


class ComponentAudit(TestCase):
    def test_public_paths(self):
        groups = audit()
        for group, n, w, l, s, zero in [
            (("N", "adaptive"), 41, 5, 12, 2, 30),
            (("K", "adaptive"), 42, 3, 14, 2, 24),
            (("N", "fixed"), 41, 7, 14, 6, 0),
            (("K", "fixed"), 42, 4, 13, 3, 0),
        ]:
            v = groups[group]
            self.assertEqual(
                (
                    v["combined"],
                    v["above_both"],
                    v["below_best"],
                    v["both_seeds_and_selected"],
                ),
                (n, w, l, s),
            )
            self.assertEqual(v["initially_zero"], zero)
            self.assertEqual(v["later_variable"], zero)

    def test_fixed_weights_cannot_change(self):
        with TemporaryDirectory() as parent:
            out = Path(parent)
            copy(ROOT / "outcomes.csv", out)
            path = out / "gates.csv"
            raw = (ROOT / "gates.csv").read_text()
            path.write_text(raw.replace(",0.5,0.0,0.5,0.5,", ",0.6,0.0,0.6,0.6,", 1))
            with self.assertRaisesRegex(ValueError, "fixed gate"):
                audit(out)
