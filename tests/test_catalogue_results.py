"""Protect the denominator, proposal provenance, locks and paired measurements."""

from contextlib import redirect_stdout
from io import StringIO
from unittest import TestCase
from unittest.mock import patch

from examples.researchers.results.catalogue_ranked import verify


class CatalogueResults(TestCase):
    def test_reconstruct_and_enumerate(self):
        with redirect_stdout(StringIO()):
            verify.verify()

    def test_reject_corrupt_tables(self):
        load = verify.read
        for target, col, value in [
            ("paired", "", ""),
            ("panels", "final_3", "1.25"),
            ("experiments", "program", "changed"),
            ("decisions", "recalled", "unknown"),
            ("validation", "earlier_edit", "8"),
            ("sizes", "program", "changed"),
            ("primary", "bonferroni_10", "3"),
        ]:

            def mutate(name, target=target, col=col, value=value):
                rows = load(name)
                if name != target:
                    return rows
                if not col:
                    return rows[:-1]
                rows[0][col] = value
                return rows

            with (
                self.subTest(table=target),
                patch.object(verify, "read", mutate),
                self.assertRaises(ValueError),
            ):
                verify.verify()

    def test_break_equal_validation_by_size(self):
        load = verify.read

        def bigger(name):
            rows = load(name)
            if name == "sizes":
                for r in rows:
                    if (
                        r["task"] == "discovery.dnn.compatibility"
                        and r["draw"] == "2"
                        and r["edit"] == "3"
                    ):
                        r["parameters"] = str(int(r["parameters"]) + 1)
            return rows

        with (
            patch.object(verify, "read", bigger),
            self.assertRaisesRegex(ValueError, "Wrong validation winner"),
        ):
            verify.verify()

    def test_exact_minimum_for_unanimous_changes(self):
        self.assertEqual(verify.exact([0.0] * 14), 1)
        self.assertEqual(verify.exact([1.0] * 4 + [0.0] * 10), 0.125)
        self.assertLess(10 * verify.exact([1.0] * 9), 0.05)
