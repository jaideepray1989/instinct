"""Schema-only repairs happen before policy selection and strict scoring."""

import unittest
from copy import deepcopy

from benchmark.harnesses.oss.hard import decoding, judge, protocol, tasks


class ResponseDecoding(unittest.TestCase):
    def test_canonical_plans_keep_singleton_vectors_and_order(self):
        for task, plan in {
            "bfcl-arguments": [[7], 12],
            "bfcl-parallel": [[2, 1, 2], 23],
            "bfcl-relevance": [[1], 4],
            "bfcl-router": [3, 1],
            "api-bank-dialogue": ["uk", 1700],
            "when2call-clarify": [2, 14],
        }.items():
            with self.subTest(task=task):
                raw = [7, 3, None, plan]
                self.assertTrue(decoding.valid_plan(task, plan))
                self.assertEqual(decoding.normalize(task, raw), (raw, ()))

    def test_repair_is_idempotent_and_independent_of_labels(self):
        raw = [7, 3, "call", [[1, {"city": "Oslo"}]], [[[2], [14]]]]
        original = deepcopy(raw)
        task = "when2call-clarify"
        canonical, edits = decoding.normalize(task, raw)
        self.assertEqual(canonical, [7, 3, "call", [2, 14]])
        self.assertTrue(edits)
        self.assertEqual(decoding.normalize(task, canonical), (canonical, ()))
        for row in ({"task": task}, {"task": task, "target": "ask", "split": "test"}):
            self.assertEqual(protocol.parse(row, 7, raw), (3, "call", [2, 14]))
        self.assertEqual(raw, original)

    def test_no_guessing_or_type_coercion(self):
        for plan in (
            [[1, 2], 3],
            [[True], 3],
            [1, [False]],
            [[1.0, 2]],
            [["1", 2]],
            [],
            None,
        ):
            with self.subTest(plan=plan):
                raw = [1, 2, "ask", plan]
                self.assertEqual(
                    decoding.normalize("when2call-clarify", raw), (raw, ())
                )
                self.assertFalse(decoding.valid_plan("when2call-clarify", plan))
        self.assertFalse(decoding.valid_plan("bfcl-arguments", [[True], 1]))

    def test_extra_call_needs_a_matching_explicit_action(self):
        row = {"task": "when2call-clarify"}
        for action, payload in (
            ("ask", [[1, {}]]),
            ("decline", [[1, {}]]),
            ("call", [[True, {}]]),
            ("call", [[1, []]]),
            ("call", [[1, {}], [2, {}]]),
        ):
            raw = [1, 2, action, payload, [2, 14]]
            self.assertEqual(protocol.parse(row, 1, raw), (2, None, None))
        self.assertIsNone(protocol.parse(row, 1, [1, 2, [[1, {}]], [2, 14]])[1])

    def test_policy_receives_decoded_plan_before_selecting_helper(self):
        task = tasks.CATALOG["bfcl-router"]
        state = {
            "limit": 10,
            "providers": [["east", 1, 1, 0, 2, 0], ["west", 2, 1, 0, 3, 0]],
        }
        raw = [7, 3, [[1, {}]], [[1, 1]]]
        answer = protocol.parse({"task": task.id}, 7, raw)
        policy = dict(task.starter, tools=task.variants["tools"][3])
        trace = tasks.execute(task, state, [answer], policy)
        self.assertEqual(trace["calls"][0]["plan"], [1, 1])
        self.assertEqual(trace["calls"][1]["helper"], "find a cross-zone backup")
        self.assertEqual(trace["output"]["plan"], [1, 2])
        self.assertEqual(raw[3], [[1, 1]])

    def test_repairs_do_not_correct_bad_decisions_or_values(self):
        task = tasks.CATALOG["when2call-clarify"]
        row = {"task": task.id, "target": "ask"}
        state = {"now": 10, "desks": [["*", 0, 100, 14]]}
        for action, wait, expected in (("ask", 14, 1), ("call", 14, 0), ("ask", 15, 0)):
            answer = protocol.parse(row, 1, [1, 2, action, [[1], wait]])
            trace = tasks.execute(task, state, [answer], task.starter)
            self.assertEqual(judge.grade(row, state, trace)["joint"], expected)
