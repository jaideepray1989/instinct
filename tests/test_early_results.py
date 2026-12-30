"""Check the paired receipts, aggregation, exact test and failure cases offline."""

from contextlib import redirect_stdout
from io import StringIO
from unittest import TestCase
from unittest.mock import patch

from examples.researchers.results.early_ranked import summarize


class EarlyStudyTests(TestCase):
    def test_recorded_study(self):
        with redirect_stdout(StringIO()):
            summarize.verify()

    def test_ties_and_zero_differences(self):
        self.assertEqual(summarize.exact([0] * 14), 1)
        self.assertEqual(summarize.exact([0, 1, 1, 1]), 0.25)
        self.assertEqual(summarize.exact([-1, 1, 0, 1, -1]), 1)

    def test_refit_change_rejected(self):
        original = summarize.read

        def altered(file):
            rows = original(file)
            if file == "panels":
                rows[0]["final_3"] = "0"
            return rows

        with (
            patch.object(summarize, "read", altered),
            self.assertRaisesRegex(ValueError, "Mismatch"),
        ):
            summarize.verify()

    def test_dropped_draw_rejected(self):
        original = summarize.read

        def altered(file):
            rows = original(file)
            return rows[:-1] if file == "paired" else rows

        with (
            patch.object(summarize, "read", altered),
            self.assertRaisesRegex(ValueError, "Unmatched sample"),
        ):
            summarize.verify()
