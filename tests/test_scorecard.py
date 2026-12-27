import csv
import json
import unittest
from importlib.util import find_spec

from scripts import scorecard

HAS_CPU = all(find_spec(name) for name in ("numpy", "torch", "scipy", "sklearn"))


class Comparison(unittest.TestCase):
    def test_published_results(self):
        published = json.loads((scorecard.DATA / "summary.json").read_text())
        for section in published.values():
            for comparison in section["complementary_vs"].values():
                del comparison["ci95"]
        self.assertEqual(scorecard.scorecard(), published)

    def test_does_not_count_redundant_winners(self):
        with (scorecard.DATA / "plans.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        # Even a perfect extra idea can recover only the original misses.
        for row in rows:
            row.update(
                complementary_appended="1",
                complementary_extra_hit="1",
                complementary_unmatched="0",
            )
        cases = scorecard.proposals(rows)
        self.assertEqual(sum(c["complementary"]["recovered"] for c in cases), 34)
        rows[0]["complementary_appended"] = "0"
        with self.assertRaisesRegex(ValueError, "optional idea"):
            scorecard.proposals(rows)

    def test_incomplete_or_duplicate_arms_are_invalid(self):
        with (scorecard.DATA / "discovery.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        for invalid in (
            rows[:-1],
            rows + rows[:1],
            [dict(rows[0], edits="5")] + rows[1:],
        ):
            with self.assertRaises(ValueError):
                scorecard.discovery(invalid, False)

    @unittest.skipUnless(HAS_CPU, "CPU scoring dependencies required")
    def test_verified_results_and_intervals(self):
        published = json.loads((scorecard.DATA / "summary.json").read_text())
        self.assertEqual(scorecard.scorecard(verify=True), published)

    @unittest.skipUnless(HAS_CPU, "CPU scoring dependencies required")
    def test_corrupted_score_is_detected(self):
        with (scorecard.DATA / "discovery.csv").open(newline="") as f:
            row = next(csv.DictReader(f))
        row["points"] = str(float(row["points"]) + 1)
        with self.assertRaisesRegex(ValueError, "paired scores"):
            scorecard.verify_refits(row)
