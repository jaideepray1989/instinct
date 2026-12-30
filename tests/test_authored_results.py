"""Check the validation denominator, controls and author decisions."""

from unittest import TestCase
from unittest.mock import patch

from examples.researchers.results.authored_ranked import verify


class PublicReplay(TestCase):
    def test_rebuild(self):
        self.assertAlmostEqual(verify.verify(), -0.00011990948951756146)

    def test_detect_bad_tables(self):
        load = verify.table
        for name, col, value in [
            ("decisions", "choice", "unknown"),
            ("decisions", "mechanism", "wrong-arm"),
            ("backup", "base", "-2"),
            ("paired", "both_up", "9"),
            ("flow", "distinct", "1000"),
            ("paired", "seed_1_delta", "0.5"),
            ("attempts", "seed_2", "-1"),
            ("tasks", "losses", "8"),
            ("families", "gain", "0.2"),
            ("draws", "", ""),
        ]:

            def mutate(table, fields, name=name, col=col, value=value):
                rows = load(table, fields)
                if name == table:
                    key = next(iter(rows))
                    if col:
                        rows[key][col] = value
                    else:
                        del rows[key]
                return rows

            with (
                self.subTest(name),
                patch.object(verify, "table", mutate),
                self.assertRaises(ValueError),
            ):
                verify.verify()
