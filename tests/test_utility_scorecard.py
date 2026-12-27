"""The public study should be independently replayable without a model endpoint."""

import json
import unittest

from scripts.utility_scorecard import ROOT, summarize


class UtilityReplay(unittest.TestCase):
    def test_scorecard(self):
        actual = summarize()
        self.assertEqual(
            actual, json.loads((ROOT / "summary.json").read_text(encoding="utf-8"))
        )
        for item in actual["policies"].values():
            self.assertEqual(sum(item["rewards"]), item["applied"])
            self.assertEqual(sum(item["vs_gate"]), 250)
            self.assertEqual(len(item["curve"]), 5)
