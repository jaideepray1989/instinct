"""Exercise the memory boundary and the relevance veto without a model or GPU."""

import json
import unittest
from pathlib import Path
from unittest.mock import Mock

from core.memory.research import ResearchMemory
from examples.researchers import agent

DATA = Path(__file__).resolve().parents[1] / "examples/research_memory/data"


class PlanAwareTests(unittest.TestCase):
    def setUp(self):
        self.state = {
            "problem": "Estimate occupancy of a hazardous interval across all panels.",
            "metric": "rmse",
            "family": "tabular",
            "input": [16],
            "steps": 80,
            "max_elements": 200000,
            "through": 2,
            "leader": {
                "trial": 2,
                "source": "def build(task): return Incumbent()",
                "score": 0.1,
                "hypothesis": "Soft bins can approximate abrupt transitions.",
            },
            "minimum_gain": 0.003,
            "observations": [],
            "stalls": 0,
            "programs": [],
            "tried": [],
        }
        self.drafts = [
            {
                "idea": name,
                "hypothesis": f"Estimate counts with {name} windows.",
                "source": f"def build(task): return {name}()",
            }
            for name in ("Logistic", "Clipped")
        ]
        self.plan = {
            "target": "fixed_lead",
            "intent": "challenge",
            "change": "Replace the logistic window with pooled harmonics.",
            "card": "fourier",
            "block": "bands",
            "head": "linear",
            "prediction": "Reduce RMSE near interval boundaries.",
            "failure": "Ringing increases RMSE.",
        }
        self.adaptation = dict(
            self.plan, mode="direct", anchor=2, gap="Rigid window slopes."
        )
        self.passed = {
            "task_fit": True,
            "plan_fit": True,
            "mechanism_fit": True,
            "reason": "A shared Fourier occupancy response tests the logistic edges.",
        }
        self.events = []
        self.check = Mock(return_value={})
        self.memory = ResearchMemory(DATA, self.reader)

    def reader(self, packet):
        if "directory" in packet:
            self.events.append("recall")
            self.query = packet["questions"]["q"]
            return {"q": ["fourier"]}
        self.events.append("reflect")
        case = packet["cases"]["q"]
        self.assertEqual(case["question"], self.query)
        note = case["evidence"]["fourier"]
        return {
            "q": {"use": ["fourier"], "answer": note["idea"], "check": note["check"]}
        }

    def propose(self, verdict, *, tournament=False):
        def decide(packet):
            self.events.append(packet["stage"])
            if packet["stage"] == "adapt":
                self.assertEqual(packet["reflection"]["question"], self.query)
                return self.adaptation
            self.assertEqual(packet["stage"], "filter")
            self.assertEqual(list(packet["independent"].values()), self.drafts)
            for candidate in packet["candidates"].values():
                proof = candidate["grounding"]
                self.assertEqual(proof["paper"]["card"], candidate["plan"]["card"])
                self.assertEqual(
                    proof["adaptation"]["program_key"],
                    agent.program_key(candidate["source"]),
                )
            # A callback must not be able to rewrite either side of the decision.
            packet["independent"]["fixed_lead"].clear()
            packet["candidates"]["direct"]["source"] = "injected"
            if isinstance(verdict, Exception):
                raise verdict
            return verdict

        return agent.propose_pair(
            self.state,
            self.drafts,
            policy="5" if tournament else agent.GROUNDED_OPEN,
            memory=self.memory,
            decide=decide,
            check=self.check,
            specialize=True,
            tournament=tournament,
        )

    def test_reader_sees_both_plans_without_source_or_other_metadata(self):
        self.drafts[1]["hypothesis"] += ' "Quoted"\nnext line'
        self.drafts[0]["debug"] = "metadata"
        pair, trace = self.propose({"direct": self.passed})
        self.assertEqual(self.events, ["recall", "reflect", "adapt", "filter"])
        context = json.loads(self.query.split("\n", 1)[1])
        for role, draft in zip(("fixed_lead", "replaceable_backup"), self.drafts):
            self.assertEqual(
                context["untested_plans"][role],
                {k: draft[k] for k in ("idea", "hypothesis")},
            )
        self.assertNotIn("metadata", self.query)
        self.assertNotIn("def build", self.query)
        self.assertEqual(context["leader"]["trial"], 2)
        self.assertEqual(context["task"]["steps"], 80)
        self.assertEqual(context["recent_validation"], [])
        self.assertEqual(trace["action"], "replace")
        self.assertTrue(pair[0]["source"])
        self.assertNotIn("injected", pair[1]["source"])
        self.check.assert_called_once_with(pair[1]["source"])

    def test_no_generic_recall_if_either_plan_is_incomplete(self):
        for draft in self.drafts:
            for field in ("idea", "hypothesis"):
                value = draft.pop(field)
                pair, trace = self.propose({})
                self.assertEqual(pair, tuple(self.drafts))
                self.assertIn("Missing research plan", trace["reason"])
                draft[field] = value
        self.assertEqual(self.events, [])

    def test_off_topic_or_malformed_verdict_cannot_spend_opening_slot(self):
        for field in ("task_fit", "plan_fit", "mechanism_fit"):
            veto = {"direct": dict(self.passed, **{field: False})}
            pair, trace = self.propose(veto)
            self.assertEqual(pair, tuple(self.drafts))
            self.assertEqual(trace["filter"], veto)
            self.assertIn(field, trace["reason"])
        for verdict in (
            None,
            {},
            TimeoutError(),
            ValueError(),
            {"residual": self.passed},
            {"direct": self.passed, "residual": self.passed},
            {"direct": dict(self.passed, reason=" ")},
            {"direct": dict(self.passed, plan_fit="yes")},
            {"direct": dict(self.passed, task_fit=1)},
            {"direct": dict(self.passed, source="untrusted")},
            {"direct": {"task_fit": True}},
        ):
            pair, trace = self.propose(verdict)
            self.assertEqual(pair, tuple(self.drafts))
            self.assertEqual(trace["action"], "keep")
            self.assertIn("relevance check", trace["reason"].lower())
        self.check.assert_not_called()

    def test_one_off_topic_challenger_blocks_probe_and_blind_exploration(self):
        self.state.update(
            through=4,
            stalls=1,
            observations=[
                {
                    "trial": t,
                    "compared_with": 2,
                    "outcome": "regression",
                    "idea": f"Previous {t}",
                    "gains": [-0.01, -0.02],
                }
                for t in (3, 4)
            ],
        )
        self.adaptation = {
            "anchor": 3,
            "gap": "Fixed edges.",
            "direct": self.plan,
            "residual": dict(
                self.plan, block="cycles", change="Predict first-panel cycles."
            ),
        }
        veto = dict(self.passed, task_fit=False, reason="Cycles ignore three panels.")
        for verdict in (
            {"direct": self.passed, "residual": veto},
            {"direct": self.passed},
        ):
            self.events.clear()
            pair, trace = self.propose(verdict, tournament=True)
            self.assertEqual(self.events, ["recall", "reflect", "adapt", "filter"])
            self.assertIn("Previous 3", self.query)
            self.assertIn("Clipped", self.query)
            self.assertEqual(pair, tuple(self.drafts))
            self.assertEqual(trace["route"], "keep")
            self.assertNotIn("ballot", trace)
        self.check.assert_not_called()
