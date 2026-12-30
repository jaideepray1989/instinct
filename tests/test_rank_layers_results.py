"""Public menu audits retain every draw and check actual and counterfactual choices."""

from unittest import TestCase

from examples.researchers.results.rank_layers import verify


class StudyChecks(TestCase):
    def setUp(self):
        self.rows = verify.load("options")

    def test_coverage_and_summary(self):
        audit = verify.verify()
        self.assertEqual(len(audit["histories"]), 126)
        self.assertEqual(len(audit["tasks"]), 14)
        self.assertEqual(len(audit["summary"]), 9)
        self.assertEqual(len(audit["comparisons"]), 36)
        for r in audit["histories"]:
            self.assertGreaterEqual(r["vote"], r["prior"])
            self.assertGreaterEqual(r["regret"], 0)
            self.assertGreaterEqual(r["ceiling"], r["uniform"])

    def test_missing_and_repeated_paths(self):
        with self.assertRaisesRegex(ValueError, "duplicate option"):
            verify.validate([*self.rows, self.rows[0]])
        with self.assertRaisesRegex(ValueError, "Missing menu"):
            verify.validate([r for r in self.rows if r["task"] != self.rows[0]["task"]])

    def test_wrong_prefix(self):
        self.rows[0]["prefix"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "common edits"):
            verify.validate(self.rows)

    def test_changed_vote(self):
        next(r for r in self.rows if r["voted"] == "1")["voted"] = "0"
        with self.assertRaisesRegex(ValueError, "Incomplete choice"):
            verify.validate(self.rows)

    def test_changed_result(self):
        self.rows[0]["retained"] = "0.0"
        with self.assertRaisesRegex(ValueError, "retained score"):
            verify.validate(self.rows)

    def test_missing_attachment_uses_backup(self):
        menus = verify.validate(self.rows)
        k = next(k for k, m in menus.items() if "residual" not in m)
        r = verify.histories({k: menus[k]})[0]
        self.assertEqual(r["backup"], r["residual"])
        self.assertEqual(r["backup_raw"], r["residual_raw"])
        self.assertEqual(r["size"], len(menus[k]))
