"""Verify the offline leaderboard and its separate comparisons."""

import unittest
from unittest.mock import patch

from scripts import leaderboard


class Leaderboard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.studies = leaderboard.tables()

    def test_published_tables_match_measurements(self):
        page = leaderboard.PAGE.read_text(encoding="utf-8")
        self.assertEqual(leaderboard.refresh(page, self.studies), page)
        self.assertEqual(
            set(self.studies), {"architecture", "unified", "utility", "complementary"}
        )

    def test_full_current_run_required(self):
        with self.assertRaisesRegex(ValueError, "all tasks"):
            leaderboard.architecture(leaderboard.results_card.read())
        self.assertIn("Hybrid vs Ada", self.studies["architecture"])
        self.assertIn("Sign test p", self.studies["architecture"])
        self.assertIn("Result SHA-256", self.studies["architecture"])

    def test_ranks_restart_and_ties_ignore_points(self):
        expected = {
            "unified": [1, 2, 2, 4, 5, 5],
            "utility": [1, 2, 3, 3, 3, 3],
            "complementary": [1, 2, 3, 4],
        }
        for name, ranks in expected.items():
            with self.subTest(study=name):
                rows = self.studies[name].splitlines()[2:]
                self.assertEqual([int(r.split("|")[1]) for r in rows], ranks)

    def test_plan_budgets_and_averages(self):
        self.assertIn(
            "| 2 | Evidence gate | 29.8 | 10 | 11.375 | 119.8 | 120.8 | 119 |",
            self.studies["unified"],
        )
        self.assertIn(
            "| 2 | Evidence gate | 27.8 | 11 | 9.884 | 119 | 119 | 38.8 |",
            self.studies["utility"],
        )
        self.assertIn(
            "| 1 | Evidence gate | 29 | 11 | 15.178 | 141 | 142 | 24 |",
            self.studies["complementary"],
        )

    def test_check_rejects_stale_scores_without_rewriting(self):
        with (
            patch.object(leaderboard, "PAGE") as page,
            patch.object(leaderboard, "tables", return_value={"test": "new"}),
            patch("sys.argv", ["leaderboard", "--check"]),
        ):
            page.read_text.return_value = "Title\n<!-- test -->\nold\n<!-- /test -->"
            with self.assertRaisesRegex(SystemExit, "Stale"):
                leaderboard.main()
            page.write_text.assert_not_called()

    def test_invalid_markers_do_not_overwrite_prose(self):
        start, end = "<!-- test -->", "<!-- /test -->"
        for invalid in ("", start, end + start, start + start + end):
            with (
                self.subTest(page=invalid),
                self.assertRaisesRegex(ValueError, "markers"),
            ):
                leaderboard.refresh(invalid, {"test": "new"})
