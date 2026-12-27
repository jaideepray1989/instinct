"""Keep third-party notices aligned with the released research proposal cases."""

import unittest

from benchmark.proposals import pages


class AttributionTests(unittest.TestCase):
    def test_data_license_stays_with_its_collection(self):
        for case in pages.load_cases():
            with self.subTest(case=case.id):
                text = (pages.PAGES / case.path).read_text(encoding="utf-8")
                self.assertEqual(
                    "https://creativecommons.org/licenses/by/4.0/" in text,
                    case.suite == "archive/original",
                )
                if case.suite == "archive/original":
                    self.assertIn(
                        "[WinningIdeaBench](../../../archive/original/README.md)", text
                    )
                    self.assertIn("adapted", text)
                    self.assertIn("cited studies retain their own terms", text)
                    self.assertEqual(
                        "2026 Autolab AI" in text,
                        "autolab-ai/EV-estimation" in case.key["source"]["url"],
                    )
                    self.assertEqual(
                        case.key["evidence"], [case.key["source"]["locator"]]
                    )

    def test_only_reviewed_collections_ship(self):
        archive = pages.ROOT / "archive"
        self.assertEqual(
            {
                p.name
                for p in archive.iterdir()
                if p.is_dir() and p.name != "__pycache__"
            },
            {"original"},
        )
        self.assertEqual(list(archive.rglob("*.zip")), [])
        self.assertEqual(set(pages.SUITES), {"archive/original", "oss"})
