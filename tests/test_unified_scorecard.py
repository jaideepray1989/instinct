"""Offline checks for the locked unified comparison."""

import json
import unittest

from scripts import unified_scorecard as scorecard
from scripts.utility_scorecard import records


class UnifiedReplay(unittest.TestCase):
    def test_scorecard(self):
        actual = scorecard.summarize()
        expected = (scorecard.ROOT / "summary.json").read_text(encoding="utf-8")
        self.assertEqual(actual, json.loads(expected))
        for name, stats in actual["policies"].items():
            with self.subTest(policy=name):
                self.assertEqual(sum(stats["rewards"]), stats["applied"])
                self.assertLessEqual(stats["selected"], stats["applied"])
                self.assertEqual(sum(stats["vs_plain"]), 250)
                self.assertEqual(sum(stats["vs_evidence"]), 250)
                self.assertEqual(len(stats["curve"]), 5)
                self.assertAlmostEqual(
                    stats["expanded"], actual["top5"] + stats["recovered"]
                )
                self.assertAlmostEqual(
                    stats["fixed5"], stats["expanded"] - stats["displaced"]
                )

    def test_inconsistent_paired_measurements(self):
        row = next(records("discovery"))
        validation, refits = {}, {}
        scorecard.check_measurements(row, validation, refits)
        for field in ("t2_val1", "t7_val2", "pack1_incumbent3", "pack2_final1"):
            with (
                self.subTest(field=field),
                self.assertRaisesRegex(ValueError, "Inconsistent scores"),
            ):
                changed = dict(row, **{field: str(float(row[field]) + 0.1)})
                scorecard.check_measurements(changed, validation, refits)

    def test_replacing_the_only_hit(self):
        question = {
            "id": "q",
            "family": "f",
            "track": "t",
            "p1": "0",
            "p2": "0",
            "p3": "0",
            "p4": "0",
            "p5": "1",
            "m1": "0",
            "m2": "1",
        }
        row = {
            "id": "q",
            "family": "f",
            "track": "t",
            "top1": "0",
            "top5": "1",
            "extra": "1",
            "extra_hit": "0",
            "expanded": "1",
            "recovered": "0",
            "fixed5": "0",
            "displaced": "1",
        }
        scorecard.check_plan(row, question)
        with self.assertRaisesRegex(ValueError, "fixed5"):
            scorecard.check_plan(dict(row, fixed5="1"), question)
        scorecard.check_plan(dict(row, extra="0", fixed5="1", displaced="0"), question)
        # Replacing a winner with another winner does not recover a miss.
        row.update(extra="2", extra_hit="1", fixed5="1", displaced="0")
        scorecard.check_plan(row, question)
        with self.assertRaisesRegex(ValueError, "recovered"):
            scorecard.check_plan(dict(row, recovered="1"), question)
        scorecard.check_plan(dict(row, top5="0", recovered="1"), dict(question, p5="0"))
