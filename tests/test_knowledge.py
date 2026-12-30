import json
import unittest
from copy import deepcopy
from pathlib import Path

from core.memory.knowledge import Knowledge

DATA = Path(__file__).resolve().parents[1] / "examples/research_memory/data"


class TestKnowledge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = Knowledge.load(DATA)
        cls.cards = json.loads((DATA / "cards.json").read_text())
        cls.rows = json.loads((DATA / "comparisons.json").read_text())

    def test_all_history_is_paired_and_reversible(self):
        pairs = set()
        for i in range(1, 256):
            k = f"H{i:03}"
            a, b = self.kb.record(k), self.kb.record("-" + k)
            self.assertEqual(a["source"], b["source"])
            self.assertEqual(a["wins"], b["losses"])
            self.assertEqual(a["losses"], b["wins"])
            self.assertEqual(a["mixed"], b["mixed"])
            self.assertEqual(a["before"], b["after"])
            self.assertEqual(a["after"], b["before"])
            for x, y in zip(a["pairs"], b["pairs"], strict=True):
                self.assertEqual(x["before_trial"], y["after_trial"])
                self.assertEqual(x["gains"], [-v for v in y["gains"]])
                pairs.add((a["donor"], *sorted((x["before_trial"], x["after_trial"]))))
        self.assertEqual(len(pairs), 544)
        self.assertEqual(len({p[0] for p in pairs}), 51)

    def test_reverse_order_and_unstable_results(self):
        r = dict(self.rows[0], before="a", after="b", gains=[1.0, 1.0])
        other = dict(r, from_trial=99, to_trial=100, before="b", after="a")
        mixed = dict(r, from_trial=102, to_trial=103, gains=[0, 1.0])
        k = Knowledge({}, [r, other, mixed])
        rec = k.record("H001")
        self.assertEqual((rec["wins"], rec["losses"], rec["mixed"]), (1, 1, 1))
        self.assertEqual(k.snapshot, Knowledge({}, [mixed, r, other]).snapshot)
        self.assertNotIn("gains", k.catalog())

    def test_incomplete_and_double_counted_pairs(self):
        r = self.rows[0]
        for data in (
            [r, r],
            [r, dict(r, to_trial=r["from_trial"], from_trial=r["to_trial"])],
            [dict(r, gains=[2])],
            [dict(r, gains=[1, float("nan")])],
            [dict(r, before=r["after"])],
            [dict(r, from_trial=True)],
        ):
            with self.assertRaises(ValueError):
                Knowledge(self.cards, data)

    def test_scoped_notes_do_not_collapse(self):
        self.assertEqual(len(self.cards), 66)
        a = self.kb.record("tcn")
        b = self.kb.record("tcn-time")
        self.assertEqual(a["url"], b["url"])
        self.assertNotEqual(a["families"], b["families"])
        a["families"].append("fake")
        self.assertNotIn("fake", self.kb.record("tcn")["families"])

    def test_readers_are_separated(self):
        calls = []

        def reader(p):
            calls.append(p)
            if "directory" in p:
                return {"q": ["gru"]}
            self.assertNotIn("directory", p)
            self.assertEqual(set(p["cases"]["q"]["evidence"]), {"gru"})
            return {
                "q": {
                    "use": ["gru"],
                    "answer": "Compare two recurrent cells.",
                    "check": "Match the parameters.",
                }
            }

        result = self.kb.ask("What did the GRU comparison include?", reader)
        self.assertEqual(len(calls), 2)
        self.assertEqual(result["evidence"]["gru"]["url"], self.cards["gru"]["url"])
        self.assertEqual(result["status"], "answered")

    def test_invalid_reference_and_wrong_question(self):
        p = self.kb.request({"a": "What could validate this?"})
        for prediction in (
            {"a": ["oops"]},
            {"a": ["H001", "-H001"]},
            {"a": ["gru", "gru"]},
            {"a": ["gru", "convseq", "pool", "time", "rope"]},
            {"b": []},
            {"a": [None]},
        ):
            with self.assertRaises(ValueError):
                self.kb.review(p, prediction)
        with self.assertRaises(ValueError):
            self.kb.review(dict(p, snapshot="stale"), {"a": []})

    def test_cross_question_evidence_and_tampering(self):
        p = self.kb.request(
            {"a": "Tell me about encoding positions", "b": "Test the mixer"}
        )
        s = {"a": ["rope"], "b": ["gru"]}
        review = self.kb.review(p, s)
        resp = {
            "a": {"use": ["gru"], "answer": "A", "check": "B"},
            "b": {"use": [], "answer": "A", "check": "B"},
        }
        with self.assertRaises(ValueError):
            self.kb.resolve(p, s, review, resp)
        resp["a"]["use"] = []
        bad = deepcopy(review)
        bad["cases"]["a"]["evidence"]["rope"]["idea"] = "substituted"
        with self.assertRaises(ValueError):
            self.kb.resolve(p, s, bad, resp)
        resp["b"]["url"] = "invented"
        with self.assertRaises(ValueError):
            self.kb.resolve(p, s, review, resp)

    def test_abstain(self):
        def reader(p):
            if "directory" in p:
                return {"q": []}
            return {
                "q": {
                    "use": [],
                    "answer": "No signed timing data.",
                    "check": "Profile the run.",
                }
            }

        res = self.kb.ask("What is the measured GPU time?", reader)
        self.assertEqual(res["status"], "abstained")
        self.assertEqual(res["evidence"], {})
