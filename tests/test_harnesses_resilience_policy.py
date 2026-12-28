"""The same prompt applies to both proposals and only one field can be revised."""

import unittest
from copy import deepcopy
from unittest.mock import patch

from benchmark.harnesses.oss.hard import contracts, helpers
from benchmark.harnesses.oss.hard.protocol import PROMPTS
from benchmark.harnesses.oss.resilience import tasks


class ResiliencePolicy(unittest.TestCase):
    def test_every_policy_observes_the_shared_budget(self):
        call = [1, {"x": 2}]
        proposals = {
            "bfcl-arguments": ([call], [[1], 8]),
            "bfcl-router": ([call], [1, 2]),
            "bfcl-parallel": ([call, call], [[1, 2], 11]),
            "bfcl-relevance": ("decline", [[1, 2], 7]),
            "api-bank-dialogue": ([call], ["uk", 500]),
            "when2call-clarify": ("ask", [1, 15]),
        }
        tools = [{"parameters": {"properties": {"x": {}}}}]
        self.assertEqual(tasks.CATALOG.keys(), proposals.keys())
        for name, task in tasks.CATALOG.items():
            decision, plan = proposals[name]
            states = [contracts.context(name, q, tools) for q in ("old", "new")]
            answers = [(i, decision, plan, 4 - i, plan) for i in (1, 2, 3)]
            before = deepcopy((states, answers))
            self.assertEqual(task.describe()["model_call_limit"], 2)
            self.assertEqual(task.describe()["helper_limit"], 1)
            self.assertEqual(task.variants["prompt"], list(PROMPTS))
            self.assertEqual(len(set(task.variants["tools"])), 10)
            for i, prompt in enumerate(PROMPTS):
                for j, rule in enumerate(task.variants["tools"]):
                    candidate = {"prompt": prompt, "tools": rule}
                    with (
                        self.subTest(task=name, prompt=i, rule=j),
                        patch.object(helpers, "assist", wraps=helpers.assist) as assist,
                    ):
                        trace = tasks.execute(task, states, answers, candidate)
                        self.assertEqual((states, answers), before)
                        calls, output = trace["calls"], trace["output"]
                        self.assertEqual(len(calls), 2 + int(j != 0))
                        self.assertEqual(assist.call_count, int(j != 0))
                        self.assertEqual([c["prompt"] for c in calls[:2]], [i, i])
                        self.assertEqual(
                            [c["confidence"] for c in calls[:2]], [i + 1, 3 - i]
                        )
                        self.assertEqual(output["decision"], decision)
                        self.assertEqual(calls[0]["decision"], decision)
                        self.assertEqual([c["plan"] for c in calls[:2]], [plan, plan])
                        expected = [deepcopy(plan), deepcopy(plan)]
                        if j:
                            event = calls[2]
                            phase, field = event["phase"], event["field"]
                            if j <= 4:
                                self.assertEqual((phase, field), divmod(j - 1, 2))
                            assist.assert_called_once_with(
                                name, states[phase], decision, plan, field
                            )
                            expected[phase][field] = event["result"]
                        self.assertEqual(output["plans"], expected)

    def test_choose_phase_and_field_before_calling_the_helper(self):
        task = tasks.CATALOG["when2call-clarify"]
        states = [
            {"now": 120, "desks": [["ask", 100, 180, 10], ["*", 100, 180, 15]]},
            {"now": 120, "desks": [["ask", 100, 180, 20], ["*", 100, 180, 5]]},
        ]

        def choose(rule, first=1, second=2, confidence=(3, 3)):
            answers = [(confidence[0], "ask", [first, 40], confidence[1], [second, 50])]
            candidate = dict(task.starter, tools=task.variants["tools"][rule])
            event = tasks.execute(task, states, answers, candidate)["calls"][2]
            return event["phase"], event["field"], event["result"]

        self.assertEqual(choose(5, first=3), (0, 0, 1))
        self.assertEqual(choose(6), (1, 1, 5))
        self.assertEqual(choose(7), (1, 1, 5))
        self.assertEqual(choose(7, confidence=(1, 3)), (0, 1, 10))
        self.assertEqual(choose(8), (0, 0, 1))
        self.assertEqual(choose(8, confidence=(3, 1)), (1, 0, 2))
        self.assertEqual(choose(9, second=1), (1, 0, 2))
        self.assertEqual(choose(9), (1, 1, 5))
        for rule in (7, 8, 9):
            self.assertEqual(choose(rule, first=0, confidence=(3, 1)), (0, 0, 1))

    def test_reject_unknown_policies_and_do_not_invent_missing_plans(self):
        task = tasks.CATALOG["bfcl-router"]
        for candidate in (
            None,
            dict(task.starter, extra=1),
            dict(task.starter, tools="both"),
            dict(task.starter, prompt="new"),
        ):
            with self.assertRaises(ValueError):
                task.validate(candidate)
        candidate = dict(task.starter, tools=task.variants["tools"][7])
        for initial, updated in ((None, [1, 2]), ([1, 2], [1]), ([1, 2, 3], [2, 3])):
            answers = [(3, [[1, {}]], initial, 2, updated)]
            trace = tasks.execute(task, [{}, {}], answers, candidate)
            self.assertEqual(len(trace["calls"]), 2)
            self.assertEqual(trace["output"]["plans"], [initial, updated])
