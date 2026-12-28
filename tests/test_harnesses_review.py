"""Exercise blind reviews with synthetic pilots and no evaluator data."""

import unittest
from itertools import permutations
from types import SimpleNamespace

from benchmark.harnesses.review import (
    AUDIT_TOOLS,
    REVIEW_TOOLS,
    audit,
    factorial,
    review,
)


def option(**switches):
    return SimpleNamespace(candidate={"config": switches})


A = option(a="on", b="off")
B = option(b="on", a="off")
BOTH = option(a="on", b="on")


def episode(order, gains, options=(A, BOTH, B)):
    calls = []

    def pilot(index):
        calls.append(index)
        return gains[index]

    env = SimpleNamespace(order=order, reference=2, options=options, pilot=pilot)
    return env, calls


class ReviewTests(unittest.TestCase):
    def test_review_always_pilots_the_same_challenger(self):
        # Each rule has a gain where the editable prompt can flip the verdict.
        for rule, gain in zip(
            REVIEW_TOOLS, (1.5, 1.5, 0.75, 2.0, 1.0, 1.5), strict=True
        ):
            for order, expected in [((2, 3, 1), True), ((1, 3, 2), False)]:
                with self.subTest(rule=rule, order=order):
                    env, calls = episode(order, {2: gain})
                    self.assertIs(review(env, rule), expected)
                    self.assertEqual(calls, [2])

    def test_review_starter_requires_more_than_one_unit(self):
        for gain, expected in [(1.0, False), (1.001, True)]:
            env, _ = episode((3, 2, 1), {2: gain})
            self.assertIs(review(env, REVIEW_TOOLS[0]), expected)

    def test_switches_define_the_joint_independent_of_order(self):
        for options in permutations((A, BOTH, B)):
            joint = options.index(BOTH) + 1
            singles = tuple(i for i in (1, 2, 3) if i != joint)
            self.assertEqual(factorial(options), (joint, singles))

    def test_audit_compares_joint_to_one_luna_selected_single(self):
        for i, rule in enumerate(AUDIT_TOOLS):
            for higher, lower in [(1, 3), (3, 1)]:
                with self.subTest(rule=rule, higher=higher):
                    env, calls = episode((2, higher, lower), {1: -1.0, 2: 2.0, 3: 3.0})
                    selected = higher if i < 4 else lower
                    self.assertIs(audit(env, rule), selected == 1)
                    self.assertEqual(calls, [2, selected])

    def test_audit_rejects_ties_and_can_require_rank_corroboration(self):
        for rule in AUDIT_TOOLS:
            env, calls = episode((2, 1, 3), dict.fromkeys((1, 2, 3), 1.0))
            self.assertIs(audit(env, rule), False)
            self.assertEqual(len(calls), 2)
        for i, expected in [(0, True), (2, False), (4, False)]:
            env, _ = episode((1, 3, 2), {1: 1.0, 2: 2.0, 3: 0.5})
            self.assertIs(audit(env, AUDIT_TOOLS[i]), expected)

    def test_audit_rejects_incomplete_panels_before_piloting(self):
        for options in [
            (A, B),
            (A, B, B),
            (A, BOTH, option(a="off", b="off")),
            (A, BOTH, option(a="off", b="yes")),
            (A, BOTH, option(b="on", c="off")),
            (A, BOTH, option(a="off", b="on", c="off")),
            (A, BOTH, SimpleNamespace(candidate={"source": "unused"})),
        ]:
            order = tuple(range(1, len(options) + 1))
            env, calls = episode(order, {}, options)
            with self.assertRaises(ValueError):
                audit(env, AUDIT_TOOLS[0])
            self.assertEqual(calls, [])

    def test_rejects_unknown_rules_invalid_rankings_and_nonfinite_pilots(self):
        for run, tools in [(review, REVIEW_TOOLS), (audit, AUDIT_TOOLS)]:
            for unknown in ["invented", None, 0]:
                env, calls = episode((1, 2, 3), {})
                with self.assertRaises(ValueError):
                    run(env, unknown)
                self.assertEqual(calls, [])
            for order in [(1, 1, 3), (0, 1, 2), (True, 2, 3)]:
                env, calls = episode(order, {})
                with self.assertRaises(ValueError):
                    run(env, tools[0])
                self.assertEqual(calls, [])
            for gain in [float("nan"), float("inf"), float("-inf")]:
                env, _ = episode((1, 2, 3), {2: gain})
                with self.assertRaises(ValueError):
                    run(env, tools[0])
