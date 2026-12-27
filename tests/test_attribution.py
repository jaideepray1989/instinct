"""Keep third-party notices aligned with the archived cases and search assets."""

import gzip
import json
import unittest
from pathlib import Path

from benchmark.proposals import pages

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "modelgrove/assets"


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
                    self.assertIn("quotations retain their own terms", text)
                    self.assertEqual(
                        "2026 Autolab AI" in text,
                        "autolab-ai/EV-estimation" in case.key["source"]["url"],
                    )
                elif case.suite == "archive/slm":
                    self.assertIn("../../../archive/slm/README.md", text)
                    self.assertIn("code only", text)
                    self.assertIn("unconfirmed", text)

    def test_search_notices_match_upstream_revisions_and_index_format(self):
        notice = (ROOT / "THIRD_PARTY.md").read_text(encoding="utf-8")
        with gzip.open(ASSETS / "source-index.json.gz", "rt", encoding="utf-8") as f:
            index = json.load(f)
        self.assertEqual(
            set(index), {"colbert", "onerec", "pygaggle", "rqvae", "splade"}
        )
        for name in [*index, "recbole", "hstu", "sasrec"]:
            with self.subTest(graph=name):
                graph = json.loads(
                    (ASSETS / f"{name}.json").read_text(encoding="utf-8")
                )
                self.assertIn(f"{graph['repo']}/blob/{graph['commit']}/", notice)
        self.assertIn("https://creativecommons.org/licenses/by-nc-sa/4.0/", notice)
        self.assertEqual(len(index["splade"]["rows"]), 14)
        rows = [row for group in index.values() for row in group["rows"].values()]
        self.assertEqual(len(rows), 70)
        for row in rows:
            self.assertEqual(set(row), {"bag", "vec"})
            terms = row["bag"].split()
            self.assertEqual(terms, sorted(terms))
