"""Planning helpers use one proposed component at a time."""

import copy
import unittest

from benchmark.harnesses.oss.hard import contracts
from benchmark.harnesses.oss.hard.helpers import assist


class PlanningHelpers(unittest.TestCase):
    def test_public_gateway_rules(self):
        tools = [{"parameters": {"properties": {"x": {}, "y": {}}}}]
        call = [1, {"x": 1, "y": False}]
        proposals = {
            "bfcl-arguments": [call],
            "bfcl-router": [call],
            "bfcl-parallel": [call, [1, {}], [1, {"y": 2}]] * 4,
            "bfcl-relevance": "decline",
            "api-bank-dialogue": [call],
            "when2call-clarify": "ask",
        }
        for task, decision in proposals.items():
            for i in range(16):
                with self.subTest(task=task, case=i):
                    state = contracts.context(task, str(i), tools)
                    expected = contracts.expected(task, state, decision)
                    plan = [None, -1]
                    before = copy.deepcopy((state, decision, plan))
                    first = assist(task, state, decision, plan, 0)
                    self.assertIsNot(first, plan)
                    second = assist(task, state, decision, first, 1)
                    self.assertIsNot(second, first)
                    self.assertEqual((state, decision, plan), before)
                    self.assertEqual(first, [expected[0], -1])
                    self.assertEqual(second, expected)

    def test_bill_the_supplied_tags(self):
        state = {"fields": {"x": [4, 8], "y": [6, 3]}, "overhead": 2, "block": 5}
        calls = [[1, {"x": 1}]]
        self.assertEqual(assist("bfcl-arguments", state, calls, [[6], 0], 1), [[6], 5])
        self.assertEqual(assist("bfcl-arguments", state, calls, [[], 0], 1), [[], 5])

    def test_backup_uses_proposed_zone(self):
        state = {
            "limit": 10,
            "providers": [
                ["east", 1, 2, 10],
                ["west", 2, 1, 10],
                ["north", 1, 1, 11],
                ["west", 1, 5, 8],
            ],
        }
        calls = [[1, {"key": 1}]]
        self.assertEqual(assist("bfcl-router", state, calls, [4, 2], 0), [1, 2])
        self.assertEqual(assist("bfcl-router", state, calls, [4, 2], 1), [4, 1])

    def test_batch_replays_lanes_and_ignores_idle_lanes(self):
        state = {"ready": [0, 1, 90], "rate": [3, 2, 1], "overhead": 2}
        calls = [[2, {"a": 0}], [1, {}]]
        plan = [[1, 1], 9]
        self.assertEqual(assist("bfcl-parallel", state, calls, plan, 0), [[1, 2], 9])
        self.assertEqual(assist("bfcl-parallel", state, calls, plan, 1), [[1, 1], 7])

    def test_gate_counts_only_proposed_rows(self):
        state = {
            "need": "read",
            "now": 60,
            "workspaces": [["read", 60, 8, 0], ["*", 61, 5, 4], ["read", 61, 3, 0]],
        }
        plan = [[2], 0]
        self.assertEqual(
            assist("bfcl-relevance", state, "decline", plan, 0), [[2, 3], 0]
        )
        self.assertEqual(assist("bfcl-relevance", state, "decline", plan, 1), [[2], 1])

    def test_committed_reset_is_local_to_one_setting(self):
        state = {
            "defaults": {"region": "de", "timeout": "3s"},
            "patches": [
                [4, "draft", "timeout", "2s"],
                [3, "committed", "timeout", None],
                [1, "committed", "timeout", "850ms"],
                [2, "committed", "region", "us"],
            ],
        }
        calls = [[1, {}]]
        plan = ["uk", 1]
        self.assertEqual(assist("api-bank-dialogue", state, calls, plan, 0), ["us", 1])
        self.assertEqual(
            assist("api-bank-dialogue", state, calls, plan, 1), ["uk", 3000]
        )

    def test_wait_for_proposed_desk_at_closing_time(self):
        state = {
            "now": 100,
            "desks": [["ask", 99, 104, 4], ["call", 90, 130, 1], ["*", 90, 130, 3]],
        }
        plan = [1, 0]
        self.assertEqual(assist("when2call-clarify", state, "ask", plan, 0), [3, 0])
        self.assertEqual(assist("when2call-clarify", state, "ask", plan, 1), [1, 1443])

    def test_malformed_inputs_are_no_ops(self):
        state = {"ready": [1, 2], "rate": [1, 2], "overhead": 3}
        calls = [[1, {}]]
        plan = [[2], -1]
        for decision in (None, [], [[True, {}]], [[0, {}]], [[1, []]], calls * 13):
            self.assertEqual(assist("bfcl-parallel", state, decision, plan, 0), plan)
        for lanes in ([0], [True], [-1], [3], [], [1, 2], None):
            malformed = [lanes, -1]
            self.assertEqual(
                assist("bfcl-parallel", state, calls, malformed, 1), malformed
            )
        for field in (False, True, 1.0, -1, 2):
            self.assertEqual(assist("bfcl-parallel", state, calls, plan, field), plan)
        for malformed in (None, [], [0], [1, 2, 3]):
            self.assertEqual(
                assist("bfcl-parallel", state, calls, malformed, 0), malformed
            )
        self.assertEqual(assist("unknown", state, calls, plan, 0), plan)
        self.assertEqual(assist("bfcl-parallel", {}, calls, plan, 0), plan)
