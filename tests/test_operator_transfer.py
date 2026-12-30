"""Rebuild the external-style stress test and check the failure paths."""

from contextlib import redirect_stdout
from io import StringIO
from unittest import TestCase
from unittest.mock import patch

from examples.researchers.results.operator_transfer import fallback_results, summarize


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

    def test_routes_and_breakdowns(self):
        rows = fallback_results.check_routes()
        self.assertEqual(sum(r["arm"] == "N" for r in rows), 24)
        self.assertEqual(sum(r["timeouts"] for r in rows), 3)
        self.assertEqual(sum(r["won"] for r in rows), 10)
        for row, saved in zip(
            fallback_results.summary(rows), summarize.read("fallback"), strict=True
        ):
            self.assertEqual({k: str(v) for k, v in row.items()}, saved)

    def test_route_cannot_choose_an_arm_from_its_score(self):
        for field, value in (
            ("arm", "E"),
            ("timeouts", "5"),
            ("slots", "4"),
            ("edit", "2"),
        ):

            def corrupt(key, field=field, value=value):
                rows = summarize.read(key)
                if key == "routes":
                    rows[0][field] = value
                return rows

            with (
                self.subTest(field=field),
                patch.object(fallback_results, "read", corrupt),
                self.assertRaises(ValueError),
            ):
                fallback_results.check_routes()

    def test_rescue_keeps_the_independent_path_unless_triggered(self):
        rows = summarize.read("rescue")
        paired = fallback_results.keyed("paired")
        original = {
            (e["task"], e["draw"], e["edit"]): e
            for e in summarize.read("experiments")
            if e["arm"] == "N"
        }
        self.assertEqual(len(rows), 42)
        self.assertEqual({(r["task"], r["draw"]) for r in rows}, paired.keys())
        for row in rows:
            key = row["task"], row["draw"]
            with self.subTest(key=key):
                self.assertEqual(row["max_edit"], paired[key]["N_edit"])
                if row["max_edit"] != "0":
                    self.assertEqual(
                        float(original[(*key, row["max_edit"])]["score"]),
                        float(row["max_validation"]),
                    )
                self.assertAlmostEqual(
                    float(row["rescue_validation"]) - float(row["max_validation"]),
                    float(row["delta"]),
                )
                self.assertEqual(bool(row["recalled"]), row["rescue"] == "1")
                self.assertEqual(row["replaced"] == "1", bool(row["tested"]))
                self.assertEqual(
                    row["won"] == "1", row["replaced"] == "1" and row["new_edit"] == "6"
                )
                if row["replaced"] == "1":
                    self.assertEqual(row["reviewed"], "1")
                    self.assertIn(row["choice"], row["available"].split())
                    self.assertIn(row["choice"], row["retained"].split())
                    self.assertNotEqual(row["sixth"], original[(*key, "6")]["program"])
                else:
                    self.assertEqual(row["sixth"], original[(*key, "6")]["program"])
                    self.assertEqual(row["max_edit"], row["new_edit"])
                    self.assertEqual(float(row["delta"]), 0)
