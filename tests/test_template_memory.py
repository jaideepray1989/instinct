"""A mechanism reader cannot replace a template, change its source or bypass review."""

from unittest import TestCase
from unittest.mock import Mock

from core.memory.mechanisms import MechanismMemory
from examples.researchers import ranked_blocks, reserve, template_memory
from examples.researchers.mechanism_memory import DATA


class TemplateTests(TestCase):
    def setUp(self):
        self.state = {
            "family": "dnn",
            "input": [16, 8],
            "metric": "ndcg@10",
            "minimum_gain": 0.01,
            "through": 2,
            "observations": [],
            "stalls": 0,
            "tried": [],
            "leader": {
                "trial": 2,
                "score": 0.5,
                "hypothesis": "generic bias",
                "source": "def build(task): return 0",
            },
            "problem": "Find the most representative candidate.",
        }
        self.drafts = [
            {
                "idea": x,
                "hypothesis": "Prefer " + x,
                "source": f"def build(task): return {i}",
            }
            for i, x in enumerate(("quality", "diversity"), 1)
        ]
        (self.block,) = ranked_blocks.BLOCKS["discovery.dnn.catalog-center"]
        self.record = "ds-deepset-center"
        self.design = {
            "block": self.block.name,
            "record": self.record,
            "target": "fixed_lead",
            "intent": "complement",
            "change": "Center attributes before distance scoring.",
            "gap": "Quality omits group position.",
            "prediction": "Help central items.",
            "failure": "Outlying products move the mean.",
            "evidence": "There are 16 items.",
            "supported": "Subtract the pooled feature mean.",
            "local": "Learn a radial shift.",
        }
        self.probe = Mock(return_value={"ok": True})

    def run_policy(self, *, design=None, retain=True, reject=None):
        read = Mock(
            side_effect=[
                {"q": [self.record]},
                {
                    "q": {
                        "use": [self.record] if retain else [],
                        "answer": "Compare with the average feature.",
                        "risk": "Outliers.",
                        "check": "Remove the centering.",
                    }
                },
            ]
        )

        def decide(packet):
            if packet["stage"] == "adapt":
                self.assertEqual(packet["template"]["source"], self.block.source)
                return self.design if design is None else design
            self.assertEqual(packet["stage"], "filter")
            return {
                name: {
                    "task_fit": True,
                    "plan_fit": True,
                    "mechanism_fit": name != reject,
                    "reason": "Checked the shared center.",
                }
                for name in packet["candidates"]
            }

        self.decide = Mock(side_effect=decide)
        result = template_memory.prepare(
            self.state,
            self.drafts,
            block=self.block,
            memory=MechanismMemory(DATA, read),
            decide=self.decide,
            check=self.probe,
        )
        self.assertEqual(read.call_count, 2)
        query = read.call_args_list[0].args[0]["questions"]["q"]["question"]
        for draft in self.drafts:
            self.assertIn(draft["hypothesis"], query)
        self.assertNotIn(self.block.name, query)
        self.assertNotIn("def build", query)
        return result

    def test_exact_registry_programs_and_provenance(self):
        bank = self.run_policy()
        self.assertEqual(len(bank.candidates), 2)
        self.assertEqual(self.probe.call_count, 2)
        for mode in ("direct", "residual"):
            obj = bank.candidates["deepsets." + mode]
            self.assertEqual(
                obj["source"], reserve.compose(self.state, self.block, mode)
            )
            self.assertEqual(obj["grounding"]["record"], self.record)
            self.assertEqual(obj["grounding"]["evidence"]["id"], self.record)
            self.assertEqual(
                obj["grounding"]["snapshot"], bank.trace["reflection"]["snapshot"]
            )

    def test_only_screened_candidates_are_probed(self):
        bank = self.run_policy(reject="deepsets.residual")
        self.assertEqual(set(bank.candidates), {"deepsets.direct"})
        self.probe.assert_called_once_with(
            reserve.compose(self.state, self.block, "direct")
        )

    def test_abstention_or_unverified_design_preserves_backup(self):
        bank = self.run_policy(retain=False)
        self.decide.assert_not_called()
        self.assertFalse(bank.candidates)
        for invalid in [
            {},
            {"source": "raise RuntimeError()"},
            {"record": "other"},
            {"target": "incumbent"},
            {"block": "other"},
        ]:
            bank = self.run_policy(design=self.design | invalid if invalid else {})
            self.assertFalse(bank.candidates)
            self.assertEqual(self.decide.call_count, 1)
        self.probe.assert_not_called()

    def test_unavailable_or_late_request(self):
        self.state["through"] = 4
        with self.assertRaises(ValueError):
            self.run_policy()
        self.state["through"] = 2
        self.state["input"] = [12, 20]
        with self.assertRaises(ValueError):
            self.run_policy()
