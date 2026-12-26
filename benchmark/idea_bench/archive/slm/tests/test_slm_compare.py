"""Regression checks for paired comparisons and incomplete coverage."""
import json
import unittest
from pathlib import Path

from winidea import core, slm_compare as cmp, slm_expansion_eval as ev


class Compare(unittest.TestCase):
    def test_exact_discordant_pairs_and_multiplicity(self):
        self.assertEqual(cmp.paired_exact([1] * 6 + [0], [0] * 6 + [0]), (6, 0, 0.03125))
        self.assertEqual(cmp.paired_exact([0, 1], [0, 1]), (0, 0, 1.0))
        self.assertEqual(cmp.holm([0.04, 0.02, 0.01]), [0.04, 0.04, 0.03])

    def test_report_replays_and_uses_only_shared_cases(self):
        dest = cmp.RESULTS
        summary, mapped = cmp.comparison(cmp.replay(dest, partial=True))
        self.assertEqual(summary, json.loads((dest / "summary.json").read_text(encoding="utf-8")))
        self.assertEqual(cmp.report(summary, mapped), (dest / "report.md").read_text(encoding="utf-8"))
        self.assertEqual(set(mapped[ev.MODEL]), set(ev.EXPANSION))
        self.assertEqual(set(summary["all_three_cases"]), set.intersection(*(set(c) for c in mapped.values())))
        for test in summary["paired"]:
            self.assertEqual(test["cases"], len(mapped[test["left"]].keys() & mapped[test["right"]].keys()))
        for run in cmp.RUNS:
            received = core.read_jsonl(dest / run / "replies.jsonl")
            scored = mapped[cmp.RUNS[run]]
            self.assertEqual({r["case_id"] for r in received}, set(scored))
            self.assertTrue(all(r["model"] == cmp.RUNS[run] and list(r["votes"]) == [ev.MODEL]
                                for r in scored.values()))
