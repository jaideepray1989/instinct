"""Mechanism index boundaries and the two-stage research contract."""

import json
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from core.memory.mechanisms import MechanismMemory, read_records
from examples.researchers import mechanism_memory as workflow

SOURCE = "ds-order-shortfall"
Q = "How do I penalize an asymmetric constraint violation?"
STATE = {
    "family": "dnn",
    "through": 2,
    "observations": [],
    "leader": {"trial": 2, "hypothesis": "Learn a generic slate context."},
    "problem": "Rank alternatives with multiple requirements.",
}
PLANS = [
    {"idea": "mean", "hypothesis": "Use mean slack."},
    {"idea": "minimum", "hypothesis": "Use minimum slack."},
]


def answer(*ids):
    return {
        "q": {
            "use": list(ids),
            "answer": "Inspect the directed deficits.",
            "risk": "Ties among feasible options.",
            "check": "Compare equal surplus with one failed requirement.",
        }
    }


class TestMechanismIndex(unittest.TestCase):
    def test_library(self):
        records = read_records(workflow.DATA)
        self.assertEqual(
            Counter(x["family"] for x in records.values()), {"dnn": 300, "gr": 400}
        )
        self.assertEqual(len({x["url"] for x in records.values()}), 156)
        self.assertEqual(
            Counter(x["basis"] for x in records.values()),
            {"paper": 610, "blog": 5, "adaptation": 85},
        )
        for field in ("name", "operator", "when", "risk", "control"):
            self.assertEqual(len({x[field].casefold() for x in records.values()}), 700)

    def test_bad_metadata(self):
        rec = read_records(workflow.DATA)[SOURCE]
        with TemporaryDirectory() as temp:
            path = Path(temp) / "malformed.json"
            for rows in (
                [rec, rec],
                [rec, dict(rec, id="dup")],
                [dict(rec, basis="evidence")],
                [dict(rec, url="http://example.org/d")],
                [dict(rec, score=1)],
                [dict(rec, locator=" ")],
            ):
                path.write_text(json.dumps(rows))
                with self.assertRaises(ValueError):
                    read_records(path)

    def test_recall_contract_and_copy(self):
        mock = Mock(side_effect=[{"q": [SOURCE]}, answer(SOURCE)])
        m = MechanismMemory(workflow.DATA, mock)
        self.assertEqual(
            [f for f in dir(m) if not f.startswith("_")], ["recall", "reflect"]
        )
        tok = m.recall(Q, family="dnn")
        self.assertEqual(tok.top_ten[0], SOURCE)
        self.assertEqual(len(set(tok.top_ten)), 10)
        self.assertEqual(len(mock.call_args.args[0]["directory"]), 300)
        tok.evidence[SOURCE]["url"] = "forged"
        result = m.reflect(tok)
        self.assertIn("arxiv.org", result["evidence"][SOURCE]["url"])
        self.assertEqual(len(mock.call_args.args[0]["cases"]["q"]["evidence"]), 1)
        with self.assertRaises(ValueError):
            m.reflect(replace(tok, question="Other problem"))
        with self.assertRaises(ValueError):
            m.reflect(replace(tok, snapshot="other"))
        self.assertEqual(mock.call_count, 2)

    def test_family_and_scope(self):
        m = MechanismMemory(workflow.DATA, lambda _: {"q": [SOURCE]})
        with self.assertRaises(ValueError):
            m.recall(Q, family="gr")
        with self.assertRaises(ValueError):
            m.recall(Q, family="sets")
        for wrong in ({"q": [SOURCE, SOURCE]}, {"other": []}, {"q": ["unknown"]}):
            with self.assertRaises(ValueError):
                MechanismMemory(workflow.DATA, Mock(return_value=wrong)).recall(
                    Q, family="dnn"
                )
        m = MechanismMemory(
            workflow.DATA, Mock(side_effect=[{"q": []}, answer(SOURCE)])
        )
        with self.assertRaises(ValueError):
            m.reflect(m.recall(Q, family="dnn"))

    def test_no_program_execution_and_citation_scope(self):
        r = workflow.consult(
            STATE, PLANS, Mock(side_effect=[{"q": [SOURCE]}, answer(SOURCE)])
        )
        for p in PLANS:
            self.assertIn(p["hypothesis"], r["question"])
        choice = {
            "record": SOURCE,
            "target": "fixed_lead",
            "hypothesis": "Measure deficits.",
            "evidence": "Several conflicts.",
            "source": "raise RuntimeError()",
        }
        bank = workflow.alternatives(
            STATE | {"leader": STATE["leader"] | {"source": "def build(task): pass"}},
            PLANS,
            r,
            choice,
        )
        self.assertEqual(len(bank), 2)
        self.assertTrue(all(x["grounding"]["record"] == SOURCE for x in bank.values()))
        for bad in [dict(choice, record="other"), dict(choice, target="a")]:
            with self.assertRaises(ValueError):
                workflow.alternatives(STATE, PLANS, r, bad)
        with self.assertRaises(ValueError):
            workflow.alternatives(STATE, list(reversed(PLANS)), r, choice)
