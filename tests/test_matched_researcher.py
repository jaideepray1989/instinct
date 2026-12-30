"""Identical code access, scoped prior evidence, and blinded paired review."""

from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from examples.researchers import agent, planning
from examples.researchers.evidence_blocks import matched


def draft(i):
    return {
        "source": f"def build(task): return ranker_{i}()",
        "idea": f"slate {i}",
        "hypothesis": f"predict {i}",
    }


def response(p):
    return {
        mode: dict.fromkeys(planning.CHECKS, True)
        | {"reason": "A gap in the second draft"}
        for mode in p["candidates"]
    }


class Matching(TestCase):
    def setUp(self):
        self.opening = [draft(3), draft(4)]
        self.final = [draft(7), draft(8)]
        self.task = SimpleNamespace(family="dnn", problem="Rank the items.")
        self.start = {
            "problem": self.task.problem,
            "family": "dnn",
            "input": [16, 8],
            "metric": "ndcg@10",
            "through": 2,
            "steps": 80,
            "leader": dict(draft(2), trial=2),
            "observations": [],
            "programs": [agent.program_key(draft(2)["source"])],
        }
        self.late = deepcopy(self.start)
        self.late.update(
            through=6,
            observations=[dict(draft(i), trial=i) for i in range(3, 7)],
            programs=[agent.program_key(draft(i)["source"]) for i in range(2, 7)],
        )
        self.author = {
            "block": next(iter(matched.menu("dnn"))),
            "target": "fixed_lead",
            "change": "Hidden author statement",
            "contrast": "Feature tradeoff",
            "risk": "Outliers",
        }

    def test_inventory_by_interface_only(self):
        d = matched.menu("dnn")
        g = matched.menu("gr")
        self.assertEqual(len(d), 24)
        self.assertEqual(len(g), 24)
        self.assertTrue(set(d).isdisjoint(g))
        self.assertTrue(all(set(p) == {"source", "description"} for p in d.values()))
        d.clear()
        self.assertEqual(len(matched.menu("dnn")), 24)
        with self.assertRaises(ValueError):
            matched.menu("slm")

    def test_plan_aware_recall_and_verified_anchors(self):
        kb = Mock()
        kb.reflect.return_value = {
            "answer": "Consider a pool.",
            "check": "Vary the set.",
        }
        with (
            patch.object(matched.grounding, "retained", return_value={}),
            patch.object(
                matched.grounding, "branches", return_value={"deepsets": {}, "dcn": {}}
            ),
        ):
            note = matched.consult(self.start, self.opening, kb)
        kb.recall.assert_called_once()
        kb.reflect.assert_called_once_with(kb.recall.return_value)
        query = kb.recall.call_args.args[0]
        for d in self.opening:
            self.assertIn(d["hypothesis"], query)
            self.assertNotIn(d["source"], query)
        a = matched.packet(self.late, self.opening, self.final, None)
        b = matched.packet(self.late, self.opening, self.final, note)
        self.assertEqual(a["choices"], b["choices"])
        self.assertEqual(set(a["choices"]), set(b["anchors"]))
        self.assertNotIn("reflection", a)
        with self.assertRaises(ValueError):
            matched.packet(self.late, list(reversed(self.opening)), self.final, note)
        with self.assertRaises(ValueError):
            matched.packet(
                self.late, self.opening, self.final, {**note, "opening": "forged"}
            )

    def test_bad_anchor_or_empty_recall_never_reaches_screen(self):
        kb = Mock()
        kb.recall.side_effect = TimeoutError()
        self.assertEqual(matched.consult(self.start, self.opening, kb), {})
        self.assertIsNone(matched.consult(self.start, self.opening, None))
        guard = Mock(side_effect=AssertionError("unexpected"))
        bank = matched.prepare(
            self.task,
            self.late,
            self.opening,
            self.final,
            {},
            author=guard,
            decide=guard,
        )
        self.assertEqual(bank.candidates, {})

    def test_only_identical_blind_packets_share_a_decision(self):
        worker = Mock(return_value={"order": ["A", "B"]})
        decide = matched.shared_review(worker)
        p = {"stage": "review", "state": {"leader": "test"}, "menu": ["A", "B"]}
        a = decide(p)
        a["order"].clear()
        self.assertEqual(decide(dict(reversed(list(p.items()))))["order"], ["A", "B"])
        self.assertEqual(worker.call_count, 1)
        decide({**p, "state": {"leader": "other"}})
        decide({**p, "stage": "screen"})
        self.assertEqual(worker.call_count, 3)
        with self.assertRaises(ValueError):
            decide({**p, "stage": "adapt"})
        matched.shared_review(worker)(p)
        self.assertEqual(worker.call_count, 4)

    def test_timeout_cannot_yield_a_second_vote(self):
        worker = Mock(side_effect=TimeoutError())
        decide = matched.shared_review(worker)
        for _ in range(2):
            self.assertEqual(decide({"stage": "review"}), {})
        worker.assert_called_once()

    def test_only_the_program_can_reach_the_vote(self):
        seen = []

        def judge(p):
            seen.append(p)
            if p["stage"] == "screen":
                return response(p)
            labels = list(p["candidates"])
            return {
                "order": labels,
                "clear": True,
                "reasons": dict.fromkeys(labels, "Reason"),
            }

        decisions = matched.shared_review(judge)
        for msg in ("First secret", "Second secret"):
            with patch(
                "examples.researchers.evidence_blocks.matched._probe", return_value={}
            ):
                bank = matched.prepare(
                    self.task,
                    self.late,
                    self.opening,
                    self.final,
                    None,
                    author=lambda p, msg=msg: dict(self.author, change=msg),
                    decide=decisions,
                )
            self.assertEqual(set(bank.candidates), {"direct", "residual"})
            pair, trace = matched.choose(
                self.task, bank, self.late, self.final, decide=decisions
            )
            self.assertEqual(pair[0], self.final[0])
            self.assertIn("vote", trace)
        self.assertEqual([p["stage"] for p in seen], ["screen", "review"])
        self.assertNotIn("secret", str(seen))
        self.assertNotIn("reflection", str(seen))
        self.assertNotIn("change", seen[1])

    def test_invalid_choice_and_invalid_screen_do_not_run_code(self):
        with patch("examples.researchers.evidence_blocks.matched._probe") as probe:
            for block in [
                self.author["block"],
                "wrong",
                "def build(task): return inject()",
            ]:
                result = matched.prepare(
                    self.task,
                    self.late,
                    self.opening,
                    self.final,
                    None,
                    author=lambda p, block=block: dict(self.author, block=block),
                    decide=lambda p: {"direct": True},
                )
                self.assertFalse(result.candidates)
                pair, _ = matched.choose(
                    self.task,
                    result,
                    self.late,
                    self.final,
                    decide=Mock(side_effect=AssertionError()),
                )
                self.assertEqual(list(pair), self.final)
            probe.assert_not_called()
