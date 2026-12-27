"""Check the protected prefix, admissibility, contrasting retrieval and scoring."""

import unittest
from copy import deepcopy

from modelgrove.memory.complementary import decide, generate
from modelgrove.memory.coverage import coverage
from modelgrove.memory.transfer import retrieve
from modelgrove.memory.utility import utility


class Complementary(unittest.TestCase):
    def setUp(self):
        self.p = dict(
            trigger=True,
            draft=[
                "pool history",
                "two heads",
                "tied embedding",
                "group code",
                "attention",
            ],
            sources={"D1": {}},
        )
        self.r = dict(
            gap="All five ignore event order",
            transfer="The domain differs but events are sequential",
            candidates=[
                dict(
                    text="Replace pooling with a GRU",
                    source="D1",
                    scores=[4, 4, 3, 3, 4],
                ),
                dict(
                    text="Use an elapsed time decay", source="Q", scores=[4, 3, 1, 4, 4]
                ),
                dict(
                    text="Weight recent transitions",
                    source="D1",
                    scores=[2, 4, 4, 4, 4],
                ),
            ],
        )

    def test_application_preserves_budget(self):
        from benchmark.combined.reserve import apply

        plans = apply(self.p, self.r)
        self.assertEqual(plans["selected"][:5], self.p["draft"])
        self.assertEqual(len(plans["selected"]), 6)
        pair = dict(self.p, draft=self.p["draft"][:2])
        result = apply(pair, self.r)
        self.assertEqual(result["selected"], [pair["draft"][0], plans["reserve"]])
        self.assertEqual(
            apply(dict(pair, trigger=False), None)["selected"], pair["draft"]
        )

    def test_append_only(self):
        before = deepcopy(self.p)

        def author(prompt, packet):
            self.assertIn("shared assumption", prompt)
            packet["draft"].reverse()
            return self.r

        out = generate(self.p, author)
        self.assertEqual(self.p, before)
        self.assertEqual(out["original"], tuple(before["draft"]))
        self.assertEqual(out["reserve"], self.r["candidates"][0]["text"])
        self.assertEqual(out["decision"]["scores"][0], 91.25)

    def test_stable_ties_and_abstention(self):
        for c in self.r["candidates"]:
            c.update(source="Q", scores=[3, 3, 1, 3, 3])
        self.assertEqual(decide(self.p, self.r)["index"], 0)
        for c in self.r["candidates"]:
            c["scores"][1] = 2
        self.assertIsNone(generate(self.p, lambda *_: self.r)["reserve"])

    def test_duplicates_sources_and_scores(self):
        for patch in (
            dict(text="  POOL  history "),
            dict(source="D8"),
            dict(source="Q"),
            dict(scores=[True] * 5),
            dict(scores=[5] * 5),
            dict(scores=[]),
        ):
            review = deepcopy(self.r)
            review["candidates"][0].update(patch)
            with self.assertRaises(ValueError):
                decide(self.p, review)
        self.r["candidates"].pop()
        with self.assertRaises(ValueError):
            decide(self.p, self.r)

    def test_no_review_outside_release(self):
        p = dict(trigger=False, draft=self.p["draft"][:2])
        self.assertIsNone(generate(p, lambda *_: self.fail())["reserve"])
        with self.assertRaises(ValueError):
            decide(p, self.r)

    def test_evidence_types_and_exclusions(self):
        profile = coverage(["mean pooling", "max pooling"], ["feature cross"])
        self.assertEqual(profile["shared"], ["pooling"])
        self.assertIn("interactions", profile["attempted"])
        facts = [
            dict(family="gr", arxiv="1", insight="History via a GRU"),
            dict(family="gr", arxiv="2", insight="History pooling"),
            dict(family="slm", arxiv="3", insight="History via attention"),
        ]
        trials = [
            dict(
                dataset=f"data{i}", ids=[f"x{i}"], family="gr", hypothesis=s, outcome=o
            )
            for i, (o, s) in enumerate(
                [
                    ("win", "recurrent history"),
                    ("regression", "history pooling"),
                    ("mixed", "history"),
                ]
            )
        ]
        out = retrieve("history", "gr", profile, facts, trials, excluded={"2"})
        self.assertEqual(set(out), {"L1", "L2", "D1", "D2"})
        self.assertEqual(out["L1"]["uncovered"], ["sequence"])
        self.assertTrue(out["L2"]["cross_family"])
        self.assertEqual(out["D2"]["outcome"], "regression")
        self.assertEqual(retrieve("history", "gr", profile, [], []), {})

    def test_credit_only_incremental(self):
        for n in range(32):
            h = [bool(n & (1 << j)) for j in range(5)]
            for extra in (False, True, None):
                v = utility(h, extra)
                self.assertEqual((v["win1"], v["win5"]), (h[0], any(h)))
                self.assertEqual(v["expanded"] - v["win5"], v["recovered"])
                self.assertEqual(v["redundant"] + v["recovered"], int(bool(extra)))
                self.assertEqual(v["appended"], extra is not None)
        with self.assertRaises(ValueError):
            utility([True] * 6, True)
