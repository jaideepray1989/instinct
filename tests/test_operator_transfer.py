"""Rebuild the external-style stress test and check the failure paths."""

from contextlib import redirect_stdout
from io import StringIO
from unittest import TestCase
from unittest.mock import patch

from examples.researchers.results.operator_transfer import summarize


class TransferCheck(TestCase):
    def test_paired_scores(self):
        with redirect_stdout(StringIO()):
            summarize.verify()

    def test_dropped_task_and_modified_scores_are_detected(self):
        load = summarize.read
        for target, column in (
            ("tasks", None),
            ("paired", "E"),
            ("panels", "final_1"),
            ("experiments", "seed_a"),
        ):

            def mutate(key, target=target, column=column):
                rows = load(key)
                if key != target:
                    return rows
                if not column:
                    return rows[1:]
                rows[0][column] = "2"
                return rows

            with (
                self.subTest(key=target),
                patch.object(summarize, "read", mutate),
                self.assertRaises(ValueError),
            ):
                summarize.verify()

    def test_exact_signed_ranks(self):
        self.assertEqual(summarize.exact([0] * 14), 1)
        self.assertEqual(summarize.exact([0, 1, 1, 1]), 0.25)
        self.assertEqual(summarize.exact([-1, 1, 0, 1, -1]), 1)
