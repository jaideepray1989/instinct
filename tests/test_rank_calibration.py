"""Exercise task exclusion and ranking on synthetic, pre-fit observations."""

from copy import deepcopy
from importlib.util import find_spec
from itertools import combinations
from unittest import TestCase, skipUnless

HAS_NUMPY = find_spec("numpy") is not None
if HAS_NUMPY:
    from examples.researchers.evidence_blocks import calibration


def review(problem, family="dnn", labels=("C1", "C2")):
    first, second = labels
    names = [first, second, "Leader", "Lead"]
    models = {
        name: {
            "elements": 4 + i,
            "entropy_nats": 1.0 + i / 10,
            "rms_contrast": 0.8 + i / 10,
            "rms_update": 1.0 + i / 10,
        }
        for i, name in enumerate(names)
    }
    pairs = [
        {
            "left": left,
            "right": right,
            "top1_disagreement": 0.2 + i / 20,
            "mean_js": 0.01 + i / 100,
            "relative_update": 0.2 + i / 10,
        }
        for i, (left, right) in enumerate(combinations(names, 2))
    ]
    packet = {
        "stage": "review",
        "state": {
            "through": 6,
            "metric": "ndcg@10",
            "family": family,
            "problem": problem,
            "minimum_gain": 0.005,
        },
        "candidates": {first: "first_program", second: "second_program"},
        "behavior": {"models": models, "pairs": pairs},
    }
    vote = {
        "order": [first, second],
        "clear": False,
        "reasons": {first: "Smaller model.", second: "Less redundant with the lead."},
    }
    return packet, vote


def evidence(problem, gains=(0.0, 0.005), family="dnn"):
    return calibration.example(
        *review(problem, family), {"C1": (gains[0],) * 2, "C2": (gains[1],) * 2}
    )


@skipUnless(HAS_NUMPY, "Requires NumPy for rank calibration")
class RankCalibrationTests(TestCase):
    def test_same_task_and_all_its_draws_are_excluded(self):
        packet, vote = review("target")
        other = [evidence(f"other {i}") for i in range(13)]
        # Conflicting outcomes from the target must not influence its own rank.
        repeated = [
            evidence(name, (0.005, 0.0)) for name in ("target", "TARGET", "  Target  ")
        ]
        expected, _ = calibration.rerank(packet, vote, other)
        actual, log = calibration.rerank(packet, vote, repeated + other)
        self.assertEqual(log["training_tasks"], 13)
        self.assertEqual(actual, expected)

    def test_duplicate_draws_cannot_supply_missing_tasks(self):
        packet, vote = review("target")
        history = [evidence(f"other {i}") for i in range(3) for _ in range(3)]
        updated, log = calibration.rerank(packet, vote, history + [evidence("target")])
        self.assertEqual(log["training_tasks"], 3)
        self.assertEqual(log["action"], "keep")
        self.assertEqual(updated, vote)

    def test_strong_transfer_is_independent_of_candidate_ids(self):
        for family in ("dnn", "gr"):
            history = [evidence(f"other {i}", family=family) for i in range(13)]
            for labels in (("C1", "C2"), ("C2", "C1")):
                with self.subTest(family=family, labels=labels):
                    packet, vote = review("target", family, labels)
                    packet["behavior"]["pairs"].reverse()
                    updated, log = calibration.rerank(packet, vote, history)
                    self.assertEqual(log["action"], "replace")
                    self.assertEqual(updated["order"], list(reversed(labels)))
                    self.assertEqual(set(updated["reasons"]), set(labels))

    def test_weak_evidence_preserves_vote(self):
        for edge in (0.0, 1e-10):
            with self.subTest(edge=edge):
                history = [evidence(f"other {i}", (0.0, edge)) for i in range(13)]
                packet, vote = review("target")
                updated, log = calibration.rerank(packet, vote, history)
                self.assertEqual(log["action"], "keep")
                self.assertEqual(updated, vote)

    def test_one_influential_problem_cannot_trigger_override(self):
        packet, vote = review("target")
        neutral = [evidence(f"other {i}", (0.0, 0.0)) for i in range(5)]
        history = neutral + [evidence("outlier")] * 3
        updated, log = calibration.rerank(packet, vote, history)
        self.assertGreater(
            log["scores"]["C2"] - log["scores"]["C1"], calibration.MIN_EDGE
        )
        self.assertAlmostEqual(log["minimum_gap"], 0.0)
        self.assertEqual(log["action"], "keep")
        self.assertEqual(updated, vote)

    def test_seed_shrinkage_clipping_and_vote_order(self):
        packet, vote = review("prior")
        vote["order"].reverse()
        gains = {"C1": (0.005, 0.0), "C2": (0.008, 0.008)}
        record = calibration.example(packet, vote, gains)
        self.assertEqual(record.utility, (1.0, 0.25))
        gains["C2"] = (-0.005, 0.01)
        self.assertEqual(calibration.example(packet, vote, gains).utility, (0.0, 0.25))

    def test_only_complete_final_reviews_may_change(self):
        packet, vote = review("target")
        history = [evidence(f"other {i}") for i in range(13)]
        audit = []
        wrapped = calibration.calibrated(lambda p: p.get("reply", vote), history, audit)
        for stage in ["adapt", "attachment", "filter"]:
            self.assertEqual(
                wrapped({"stage": stage, "reply": {"decision": "pass"}}),
                {"decision": "pass"},
            )
        self.assertEqual(wrapped(dict(packet, reply={})), {})
        self.assertEqual(audit, [])
        self.assertEqual(wrapped(packet)["order"], ["C2", "C1"])
        self.assertEqual(len(audit), 1)
        self.assertEqual(audit[0]["vote"], vote)
        self.assertEqual(audit[0]["action"], "replace")

    def test_missing_or_invalid_measurements_do_not_enter_training(self):
        packet, vote = review("prior")
        for invalid in (
            {"C1": (0.0, 0.0)},
            {"C1": (0.0, 0.0), "C2": (0.0,)},
            {"C1": (0.0, 0.0), "C2": (0.0, float("nan"))},
            {"C1": (float("inf"), 0.0), "C2": (0.0, 0.0)},
            {"C1": (1.01, 0.0), "C2": (0.0, 0.0)},
            {"C1": (True, 0.0), "C2": (0.0, 0.0)},
            {"C1": (0.0, 0.0), "C2": (float("-inf"), 0.0)},
        ):
            with self.subTest(gains=invalid), self.assertRaises(ValueError):
                calibration.example(packet, vote, invalid)

    def test_original_packets_and_orders_stay_intact(self):
        history = [evidence(f"other {i}") for i in range(13)]
        packet, vote = review("target")
        gains = {"C1": (0.0, 0.0), "C2": (0.005, 0.005)}
        before = deepcopy((packet, vote, gains))
        calibration.example(packet, vote, gains)
        snapshot = deepcopy(history)
        updated, _ = calibration.rerank(packet, vote, history)
        self.assertEqual((packet, vote, gains), before)
        self.assertEqual(history, snapshot)
        self.assertNotEqual(updated["order"], vote["order"])
