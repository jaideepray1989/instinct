"""Exercise the public upper bound and fail on inconsistent summaries."""

from unittest import TestCase
from unittest.mock import patch

from examples.researchers.results.ranking_audit import verify


class MenuAudit(TestCase):
    def test_upper_bound(self):
        self.assertAlmostEqual(verify.verify(), 0.00007019539909362364)

    def test_reject_inconsistent_evidence(self):
        load = verify.table
        for name, key, v in [
            ("options", "rank", "999"),
            ("options", "locked", "-1"),
            ("options", "raw", "0.5"),
            ("options", "measurement", "new"),
            ("reviews", "training_tasks", "14"),
            ("reviews", "regret", "0.25"),
            ("paired", "menu_gap", "-0.2"),
            ("tasks", "K_vote", "0.1"),
            ("means", "base", "0.3"),
            ("coverage", "switched", "111"),
            ("options", "", ""),
        ]:

            def change(table, fields, name=name, key=key, v=v):
                items = load(table, fields)
                if table == name:
                    i = next(iter(items))
                    if key:
                        items[i][key] = v
                    else:
                        del items[i]
                return items

            with (
                self.subTest(name, key=key),
                patch.object(verify, "table", change),
                self.assertRaises(ValueError),
            ):
                verify.verify()
