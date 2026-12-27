"""A review is a chance to challenge the lead, not permission to replace it."""

import unittest
from importlib.util import find_spec

from modelgrove.memory.evidence import Challenge, rank

HAS_ML = all(find_spec(k) for k in ("torch", "numpy", "scipy", "sklearn"))
if HAS_ML:
    from benchmark.autoresearch import challenge, engine
    from benchmark.combined import evidence
    from modelgrove import ExperimentMemory


class Ranking(unittest.TestCase):
    def setUp(self):
        self.packet = {
            "task": "a",
            "question": "Use causal inputs only",
            "draft": ["Global pooling", "Windowed attention"],
            "trigger": True,
            "observations": {
                "T3": {"dataset": "a", "gains": [-0.1, -0.2], "minimum": 0.15},
                "T4": {"dataset": "a", "gains": [-0.1, 0.5], "minimum": 0.15},
                "D1": {"dataset": "b", "gains": [0.2, 0.3], "minimum": 0.15},
                "D2": {"dataset": "b", "gains": [0.4, 0.3], "minimum": 0.15},
                "D3": {"dataset": "c", "gains": [0.1, 0.3], "minimum": 0.15},
                "D4": {"dataset": "d", "gains": [0.01, 0.01], "minimum": 0.15},
            },
        }

    def decide(self, slot=1, **evidence):
        request = Challenge(
            "M1", slot, "Test a gated causal mixer under the same budget.", **evidence
        )
        return rank(self.packet, ["Gated causal convolution"], review=request)

    def test_only_review_at_a_stall(self):
        self.assertEqual(rank(self.packet)["basis"], "abstain")
        self.packet["trigger"] = False
        self.assertEqual(
            rank(self.packet), {"order": ["P1", "P2"], "basis": "independent"}
        )
        with self.assertRaises(ValueError):
            self.decide(slot=2)

    def test_protect_without_relevant_measured_support(self):
        for support in [
            (),
            ("D1",),
            ("D1", "D2"),
            ("D1", "D4"),
            ("T4",),
            ("D1", "D3", "T3"),
        ]:
            self.assertEqual(
                self.decide(support=support),
                {"order": ["P1", "P2"], "basis": "protected"},
            )
        self.assertEqual(self.decide(against=("D1", "D3"))["basis"], "protected")

    def test_measurement_preserves_fallback(self):
        for result in [self.decide(against=("T3",)), self.decide(support=("D1", "D3"))]:
            self.assertEqual(result, {"order": ["M1", "P1"], "basis": "measured"})
        self.assertEqual(self.packet["draft"][0], "Global pooling")

    def test_remove_infeasible_only_with_a_quote(self):
        self.assertEqual(
            self.decide(violation="causal inputs only"),
            {"order": ["M1", "P2"], "basis": "constraint"},
        )
        with self.assertRaises(ValueError):
            self.decide(violation="Use bidirectional context")

    def test_one_substitution_in_a_five_plan_list(self):
        self.packet["draft"].extend(["Attention", "Stacked GRUs", "RMS normalization"])
        self.assertEqual(self.decide(slot=4)["order"], ["P1", "P2", "P3", "M1", "P5"])
        self.assertEqual(
            self.decide(support=("D1", "D3"))["order"], ["M1", "P1", "P2", "P3", "P4"]
        )

    def test_reject_invalid_or_future_citations(self):
        for kw in [
            {"slot": 0},
            {"slot": True},
            {"slot": 3},
            {"slot": 2, "support": ("D1",)},
            {"against": ("T9",)},
            {"against": ("T3",), "support": ("T3",)},
        ]:
            with self.assertRaises(ValueError):
                self.decide(**kw)
        for bad in [[0.2], [0.2, float("nan")]]:
            self.packet["observations"]["T3"]["gains"] = bad
            with self.assertRaises(ValueError):
                self.decide(against=("T3",))

    def test_no_missing_or_duplicate_ideas(self):
        for opt, request in [("M1", " global POOLING  "), ("M2", "new idea")]:
            with self.assertRaises(ValueError):
                rank(
                    self.packet,
                    [request],
                    review=Challenge(opt, 2, "A controlled ablation of pooling."),
                )


@unittest.skipUnless(HAS_ML, "Requires the CPU benchmark dependencies")
class Packets(unittest.TestCase):
    def test_trigger_and_recovery_are_local_to_history(self):
        opts = {
            "task": "next",
            "family": "vision",
            "question": "Contrast",
            "draft": list("abcde"),
        }
        for hits, expected in [
            ([], False),
            ([False], False),
            ([True, False, False], True),
            ([False, False, True], False),
        ]:
            p = evidence.plan(
                **opts, outcomes=hits, track="performance", memory=object()
            )
            self.assertEqual(p["trigger"], expected)
            self.assertFalse(p["observations"])
        with self.assertRaises(ValueError):
            evidence.plan(**opts, outcomes=[0], track="quality")

    def test_prefix_only_and_no_vote_from_failed_fits(self):
        run = challenge.start(engine.TASKS["discovery.dnn.compatibility"])
        for i in [3, 4]:
            run["trials"].append(
                {
                    "trial": i,
                    "hypothesis": "An edit",
                    "candidate": {"source": str(i)},
                    "error": "failure",
                }
            )
        run["trials"].append(object())  # unreadable next result
        args = {"draft": ["Reduced width", "Feature crosses"]}
        self.assertFalse(evidence.discovery(run, through=2, **args)["trigger"])
        p = evidence.discovery(run, through=4, **args)
        self.assertTrue(p["trigger"])
        self.assertTrue(p["combined"])
        self.assertFalse(p["observations"])
        with ExperimentMemory() as db, self.assertRaises(ValueError):
            evidence.discovery(run, through=4, memory=db, study_name="study", **args)
