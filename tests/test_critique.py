"""Boundaries between autonomous exploration, optional evidence and validation."""

import json
import unittest
from dataclasses import replace
from importlib.util import find_spec
from unittest.mock import patch

if find_spec("core") is None:
    from instinct_core import (
        ExperimentMemory,
        Trial,
        autoresearch,
        cli,
        critique,
        reflect,
    )
else:
    from core import ExperimentMemory, Trial, autoresearch, cli, critique, reflect

BASE = Trial(
    "base",
    "run",
    1,
    "synthetic-head",
    "v1",
    "dnn",
    7,
    "starter",
    score=0.10,
    config={"edit": "mixed", "signals": ["title", "pop"]},
    conditions={"slates": 128, "candidates": 20},
)
SCOPE = {
    "available": ["desc", "pop", "graph", "title"],
    "actions": {
        "ranking/description": {"add": "desc", "requires": ["title"]},
        "ranking/no_pop": {"drop": "pop"},
        "ranking/graph": {"add": "graph"},
        "ranking/brand": {"add": "brand"},
    },
}
QUERY = "ranking title description brand popularity shared reviewer graph"


def proposals(base):
    for i, score in enumerate((0.13, 0.12, 0.14), 1):
        yield replace(
            base,
            id=str(i),
            step=i + 1,
            baseline=base.id,
            score=score,
            hypothesis="proposal " + str(i),
            patterns=["independent"],
            config={"edit": str(i), "signals": ["title", "pop", "graph"]},
        )


def answer(packet, key):
    return {
        "packet_id": packet["packet_id"],
        "choice": key,
        "why": "Screens an untested feature.",
        "check": "Compare to the winner on the same split.",
    }


class Critique(unittest.TestCase):
    def setUp(self):
        self.db = ExperimentMemory()
        self.addCleanup(self.db.close)
        self.db.seed("tutorial")
        self.db.ingest([BASE, *proposals(BASE)])

    def review(self, **kw):
        args = {
            "dataset": "synthetic-head",
            "model": "dnn",
            "mode": "critique",
            "scope": SCOPE,
            "memory": self.db,
            "run": "run",
            "baseline": {"edit": "mixed"},
            "conditions": {"slates": 128, "candidates": 20},
        }
        return reflect(QUERY, **{**args, **kw})

    def test_no_early_retrieval(self):
        with patch.object(critique, "retrieve") as retrieve:
            for kw in (
                {"memory": None},
                {"run": None},
                {"as_of": 63},
                {"baseline": {}},
                {"baseline": {"edit": "wrong"}},
                {"scope": None},
            ):
                with self.subTest(kw=kw), self.assertRaises(ValueError):
                    self.review(**kw)
            retrieve.assert_not_called()

    def test_distinct_completed_blind_ideas_only(self):
        for opts in (
            {"status": "failed", "score": None, "reason": "OOM"},
            {"patterns": []},
            {"hypothesis": "proposal 1"},
            {"patterns": ["independent", "reflect:x"]},
            {"playbooks": ["ranking/graph"]},
            {"config": {}},
        ):
            with self.subTest(opts=opts), ExperimentMemory() as db:
                a, b, c = proposals(BASE)
                db.ingest([BASE, a, b, replace(c, **opts)])
                with self.assertRaises(ValueError):
                    self.review(memory=db)

    def test_no_default_and_no_exposure_of_excluded_content(self):
        packet = self.review()
        self.assertIsNone(packet["decision"])
        self.assertEqual(packet["progress"]["incumbent"], "3")
        self.assertAlmostEqual(
            packet["progress"]["independent"][1]["gap_to_best"], 0.02
        )
        self.assertEqual(
            {r["id"] for r in packet["candidates"]},
            {"ranking/description", "ranking/no_pop"},
        )
        self.assertEqual(
            [r["id"] for r in packet["counterevidence"]], ["ranking/graph"]
        )
        self.assertNotIn("ranking/brand", json.dumps(packet))
        self.assertNotIn("blocked", packet)
        for key in ("ranking/graph", "ranking/brand"):
            with self.assertRaisesRegex(ValueError, "eligible"):
                self.review(decision=answer(packet, key))
        self.assertEqual(
            self.review(decision=answer(packet, None))["decision"]["status"], "abstain"
        )
        with self.assertRaisesRegex(ValueError, "Stale"):
            self.review(k=1, decision=answer(packet, "ranking/description"))

    def test_explored_loser_cannot_return_as_new(self):
        variant = replace(
            BASE,
            id="other",
            step=5,
            baseline=BASE.id,
            score=0.11,
            hypothesis="replace pop with descriptions",
            patterns=["independent"],
            config={"signals": ["desc", "title"]},
        )
        self.db.add(variant)
        packet = self.review()
        self.assertEqual(packet["candidates"], [])
        self.assertEqual(packet["rejected"]["already_explored"], 2)
        self.assertNotIn("ranking/description", json.dumps(packet))

    def test_scope_and_exposure(self):
        for available in ([], ["desc"]):
            packet = self.review(scope=dict(SCOPE, available=available))
            self.assertEqual(packet["candidates"] + packet["counterevidence"], [])
        with ExperimentMemory() as db:
            db.ingest(self.db.records(dataset="synthetic-tail"))
            base = replace(BASE, dataset="synthetic-tail")
            db.ingest([base, *proposals(base)])
            self.assertEqual(
                self.review(memory=db, dataset="synthetic-tail")["candidates"], []
            )
        with self.assertRaises(ValueError):
            self.review(scope=dict(SCOPE, actions={"x": {"add": "x", "drop": "y"}}))

    def test_cli_packet_matches_python(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as folder:
            file = str(Path(folder) / "memory.db")
            with ExperimentMemory(file) as db:
                db.ingest(self.db.records())
            args = cli.parser().parse_args(
                [
                    "reflect",
                    "all",
                    QUERY,
                    "--mode",
                    "critique",
                    "--scope",
                    json.dumps(SCOPE),
                    "--dataset",
                    "synthetic-head",
                    "--model",
                    "dnn",
                    "--memory",
                    file,
                    "--run",
                    "run",
                    "--baseline",
                    '{"edit":"mixed"}',
                    "--conditions",
                    '{"slates":128,"candidates":20}',
                ]
            )
            self.assertEqual(cli.run(args), self.review())

    def test_callback_and_minimize(self):
        def choose(packet):
            self.assertNotIn("decision", packet)
            packet["candidates"].clear()
            return answer(packet, "ranking/description")

        result = self.review(agent=choose)
        self.assertEqual(result["decision"]["source"], "agent")
        self.assertEqual(len(result["candidates"]), 2)
        with ExperimentMemory() as db:
            base = replace(BASE, direction="min", metric="loss")
            db.ingest([base, *proposals(base)])
            result = self.review(memory=db, direction="min", metric="loss")
            self.assertEqual(result["progress"]["incumbent"], "base")
            self.assertAlmostEqual(
                result["progress"]["independent"][2]["gap_to_best"], 0.04
            )
            self.assertEqual(result["candidates"], [])


class Search(unittest.TestCase):
    def run_search(self, assisted):
        db = ExperimentMemory()
        self.addCleanup(db.close)
        db.seed("tutorial")
        db.add(BASE)
        calls = []

        def propose(question, history, evidence):
            calls.append((len(history), evidence is not None))
            self.assertEqual(question, QUERY)
            first = len(history) == 1
            if first:
                self.assertIsNone(evidence)
            else:
                self.assertEqual([r.score for r in history], [0.10, 0.13, 0.12, 0.14])
            # Mutating caller data must never affect selection or the evaluation log.
            history[0].score = 0.91
            ideas = [
                {
                    "hypothesis": "variant " + str(i),
                    "config": {"edit": str(i), "signals": ["title", "pop", "graph"]},
                }
                for i in range(len(history), len(history) + 3)
            ]
            if evidence:
                self.assertIsNone(evidence["decision"])
                self.assertEqual(evidence["progress"]["incumbent"], "base/3")
                ideas[0]["config"]["signals"].append("desc")
                ideas[0]["decision"] = answer(evidence, "ranking/description")
            return ideas

        scores = iter([0.13, 0.12, 0.14, 0.11, 0.14, 0.09])
        result = autoresearch.search(
            QUERY,
            memory=db,
            starter="base",
            scope=SCOPE if assisted else None,
            baseline={"edit": "mixed"},
            propose=propose,
            evaluate=lambda _: next(scores),
        )
        self.assertEqual(calls, [(1, False), (4, assisted)])
        self.assertEqual(result["winner"], result["independent_winner"])
        self.assertEqual(result["winner"], "base/3")
        self.assertEqual(db.get("base/4").baseline, "base/3")
        self.assertEqual(
            db.get("base/4").patterns,
            ["reflect:ranking/description"] if assisted else [],
        )
        self.assertEqual(db.get("base/5").patterns, [])
        self.assertEqual(len(result["trials"]), 7)

    def test_no_kb_never_reads_evidence(self):
        with patch.object(autoresearch, "reflect") as review:
            self.run_search(False)
            review.assert_not_called()

    def test_agent_can_reject_all_new_proposals(self):
        self.run_search(True)

    def test_failure_is_logged_and_cannot_trigger_retrieval(self):
        def invalid(_):
            raise RuntimeError("invalid fit")

        def propose(*args):
            return [
                {"hypothesis": t.hypothesis, "config": t.config}
                for t in proposals(BASE)
            ]

        with (
            ExperimentMemory() as db,
            patch.object(autoresearch, "reflect") as review,
        ):
            db.add(BASE)
            with self.assertRaisesRegex(RuntimeError, "invalid fit"):
                autoresearch.search(
                    QUERY,
                    memory=db,
                    starter="base",
                    propose=propose,
                    evaluate=invalid,
                    scope=SCOPE,
                    baseline={"edit": "mixed"},
                )
            review.assert_not_called()
            self.assertEqual(db.get("base/1").status, "failed")

    def test_blind_round_cannot_claim_evidence(self):
        with ExperimentMemory() as db:
            db.add(BASE)

            def invalid(*args):
                return [
                    {"hypothesis": t.hypothesis, "config": t.config, "decision": {}}
                    for t in proposals(BASE)
                ]

            with self.assertRaisesRegex(ValueError, "No evidence"):
                autoresearch.search(
                    QUERY, memory=db, starter="base", propose=invalid, evaluate=float
                )
            self.assertEqual(db.snapshot(), 1)


if __name__ == "__main__":
    unittest.main()
