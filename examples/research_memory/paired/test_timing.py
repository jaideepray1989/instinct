"""Review-boundary tests with synthetic menus and replay checks on the released votes."""

import unittest

from reader import get
from timing import DIR, DRAWS, KEYS, candidates, decisions, select


class DelayedTiming(unittest.TestCase):
    def test_exclude_used_and_both_drafts(self):
        task = {
            "history": [["11"], ["12"], ["13"], ["21"], ["22"], ["23"]],
            "axes": [["x", [1, 2, 3]], ["y", [1, 2, 3]]],
        }
        pair = [["31", "third"], ["32", "fourth"]]
        alts = [
            ["23", "used"],
            ["31", "fixed"],
            ["32", "same"],
            ["00", "invalid"],
            ["33", "new"],
            ["33", "duplicate"],
        ]
        self.assertEqual(
            sorted(candidates(task, pair, alts, "fixed")),
            [("alternative5", ["33", "new"]), ("backup", pair[1])],
        )
        self.assertEqual(
            candidates(task, pair, alts[:4], "fixed"), [("backup", pair[1])]
        )

    def test_blind_order_and_abstention(self):
        choices = [["33", "new"], ["32", "fourth"]]
        tags = ["alternative2", "backup"]
        self.assertEqual(select(choices, tags, [[1, 2], "new"])[0], choices[0])
        self.assertEqual(select(choices, tags, [[], "abstain"])[0], choices[1])
        self.assertEqual(select(choices, tags, [[2], "keep"])[0], choices[1])
        for bad in [[1, 1], [3], [0], [True], [-1]]:
            with self.assertRaises(AssertionError):
                select(choices, tags, [bad, "bad"])

    def test_released_inputs(self):
        self.assertEqual(len(KEYS), 21)
        for d in DRAWS:
            votes = get(DIR / f"votes/{d}.json")
            self.assertEqual(set(votes), set(KEYS))
            self.assertTrue(all(reason.strip() for order, reason in votes.values()))

    def test_repeatable_when_parent_restored(self):
        from reader import ROOT

        if not (ROOT / "mapping/last1.json").exists():
            self.skipTest("run recordings.py restore to test parent bindings")
        for d in DRAWS:
            self.assertEqual(set(decisions(d)), set(KEYS))
