"""Check training agreement on synthetic scores, gradients and matched seeds."""

import math
import unittest
from copy import deepcopy
from hashlib import sha256
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock, patch

from examples.researchers.evidence_blocks import agreement

HAS_TORCH = find_spec("torch") is not None
if HAS_TORCH:
    import torch


@unittest.skipUnless(HAS_TORCH, "Requires PyTorch")
class TrainingMetricsTests(unittest.TestCase):
    def test_ndcg_includes_rank_ten_and_averages_over_misses(self):
        scores = torch.arange(12.0).repeat(4, 1)
        targets = torch.tensor([11, 10, 2, 1])
        expected = (1 + 1 / math.log2(3) + 1 / math.log2(11)) / 4
        result = agreement.ndcg(scores, targets)
        self.assertIsInstance(result, float)
        self.assertAlmostEqual(result, expected)

    def test_ndcg_averages_tied_discounts_independently_of_column_order(self):
        scores = torch.tensor([[1.0, 3.0, 1.0, 1.0]])
        expected = sum(1 / math.log2(r + 1) for r in (2, 3, 4)) / 3
        for target in (0, 2, 3):
            self.assertAlmostEqual(
                agreement.ndcg(scores, torch.tensor([target])), expected
            )

    def test_ndcg_tie_straddling_cutoff_includes_zero_discounts(self):
        scores = torch.tensor([[2.0] * 8 + [1.0] * 4 + [0.0]])
        expected = (1 / math.log2(10) + 1 / math.log2(11)) / 4
        for target in (8, 11):
            self.assertAlmostEqual(
                agreement.ndcg(scores, torch.tensor([target])), expected
            )

    def test_ndcg_distinguishes_near_ties(self):
        scores = torch.tensor([[1.0, 1.0 + 1e-9]], dtype=torch.float64)
        self.assertAlmostEqual(agreement.ndcg(scores, torch.tensor([1])), 1.0)

    def test_alignment_uses_distinct_pairs_and_normalizes_each_row(self):
        gradients = torch.tensor([[1.0, 0.0], [7.0, 0.0], [3.0, 4.0]])
        original = gradients.clone()
        result = agreement.alignment(gradients)
        self.assertIsInstance(result, float)
        self.assertAlmostEqual(result, (1 + 0.6 + 0.6) / 3)
        self.assertTrue(torch.equal(gradients, original))
        self.assertAlmostEqual(agreement.alignment(torch.tensor([[2.0], [-3.0]])), -1)

    def test_alignment_counts_zero_vector_pairs_in_the_denominator(self):
        gradients = torch.tensor([[0.0], [1.0], [0.0], [2.0]])
        self.assertAlmostEqual(agreement.alignment(gradients), 1 / 6)
        self.assertEqual(agreement.alignment(torch.zeros(3, 2)), 0.0)

    def test_metrics_reject_nonfinite_values(self):
        for bad in (math.nan, math.inf, -math.inf):
            matrix = torch.tensor([[1.0, bad], [1.0, 0.0]])
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                agreement.ndcg(matrix, torch.tensor([0, 0]))
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                agreement.alignment(matrix)

    def test_ndcg_rejects_invalid_inputs(self):
        scores = torch.ones(1, 2)
        for logits, targets in (
            (scores[0], [0]),
            (scores[:0], []),
            (scores.long(), [0]),
            (scores, [0, 1]),
            (scores, [[0]]),
            (scores, [-1]),
            (scores, [2]),
            (scores, [0.5]),
        ):
            with self.subTest(targets=targets), self.assertRaises(ValueError):
                agreement.ndcg(logits, torch.tensor(targets))

    def test_alignment_requires_pairs_with_parameters(self):
        for shape in ((2,), (1, 2), (2, 0), (2, 3, 1)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                agreement.alignment(torch.ones(shape))


def seeds(*pairs):
    return [{"ndcg": n, "alignment": a} for n, a in pairs]


class AgreementChoiceTests(unittest.TestCase):
    def setUp(self):
        self.vote = {
            "order": ["C", "D", "B", "A"],
            "clear": True,
            "reasons": {label: f"Review of {label}" for label in "ABCD"},
        }
        self.data = {label: seeds(*[(0.5, 0.25)] * 3) for label in "ABCD"}

    def test_first_qualifier_in_review_order_moves_to_front(self):
        self.data["B"] = seeds((0.51, 0.26), (0.0, -1.0), (0.51, 0.26))
        self.data["A"] = seeds(*[(0.9, 0.9)] * 3)
        vote, data = deepcopy(self.vote), deepcopy(self.data)
        result, trace = agreement.choose(self.vote, self.data)
        self.assertEqual(result["order"], ["B", "C", "D", "A"])
        self.assertFalse(result["clear"])
        self.assertEqual(result["reasons"], vote["reasons"])
        self.assertEqual(trace["support"], {"D": 0, "B": 2, "A": 3})
        self.assertEqual(trace["original"], "C")
        self.assertEqual(trace["selected"], "B")
        self.assertEqual(self.vote, vote)
        self.assertEqual(self.data, data)

    def test_separate_metric_majorities_do_not_count_as_paired_wins(self):
        self.data["A"] = seeds((0.8, 0.6), (0.8, 0.2), (0.4, 0.6))
        result, trace = agreement.choose(self.vote, self.data)
        self.assertEqual(result, self.vote)
        self.assertEqual(trace["support"]["A"], 1)

    def test_alignment_must_be_positive_on_the_winning_seeds(self):
        self.data["C"] = seeds(*[(0.5, -0.5)] * 3)
        self.data["A"] = seeds((0.8, -0.1), (0.8, 0.0), (0.8, 0.1))
        result, _ = agreement.choose(self.vote, self.data)
        self.assertEqual(result, self.vote)

    def test_strict_tolerance_for_both_metrics(self):
        self.data = {label: seeds(*[(0.0, 0.0)] * 3) for label in "ABCD"}
        for pair in ((0.0, 0.1), (1e-12, 0.1), (0.1, 1e-12)):
            self.data["A"] = seeds(pair, pair, (0.1, 0.1))
            with self.subTest(pair=pair):
                result, _ = agreement.choose(self.vote, self.data)
                self.assertEqual(result, self.vote)
        self.data["A"] = seeds(*[(2e-12, 2e-12)] * 3)
        result, _ = agreement.choose(self.vote, self.data)
        self.assertEqual(result["order"][0], "A")

    def test_failed_or_incomplete_measurements_keep_original_vote(self):
        self.data["D"] = seeds(*[(0.8, 0.6)] * 3)
        for invalid in (
            None,
            self.data["A"][:2],
            self.data["A"] * 2,
            [None] * 3,
            [{"ndcg": 0.5}] * 3,
            seeds(*[(True, 0.2)] * 3),
            seeds(*[(-0.1, 0.2)] * 3),
            seeds(*[(0.5, 1.1)] * 3),
            seeds((math.nan, 0.2), (0.5, 0.2), (0.5, 0.2)),
            seeds((0.5, 0.2), (0.5, 0.2), (0.5, math.inf)),
        ):
            with self.subTest(invalid=invalid):
                result, _ = agreement.choose(self.vote, dict(self.data, A=invalid))
                self.assertEqual(result, self.vote)
        del self.data["A"]
        result, _ = agreement.choose(self.vote, self.data)
        self.assertEqual(result, self.vote)

    def test_duplicate_review_labels_are_invalid(self):
        self.vote["order"] = ["C", "C", "B", "A"]
        with self.assertRaises(ValueError):
            agreement.choose(self.vote, self.data)


class AgreementReviewerTests(unittest.TestCase):
    def setUp(self):
        self.task = SimpleNamespace(id="synthetic", family="dnn", problem="Rank items")
        self.packet = {
            "stage": "review",
            "state": {
                "task_id": self.task.id,
                "problem": self.task.problem,
                "family": self.task.family,
                "through": 6,
            },
            "candidates": {"C1": "# first", "C2": "# second"},
        }
        self.vote = {
            "order": ["C1", "C2"],
            "clear": True,
            "reasons": {"C1": "Simple", "C2": "Flexible"},
        }
        self.decide = Mock(return_value=self.vote)
        self.report = Mock()
        self.digests = {
            k: sha256(s.encode()).hexdigest()
            for k, s in self.packet["candidates"].items()
        }
        self.review = agreement.reviewer(
            self.task,
            self.decide,
            approved_programs=self.digests.values(),
            report=self.report,
        )
        profile = patch.object(agreement, "profile")
        self.profile = profile.start()
        self.addCleanup(profile.stop)

    def test_other_stages_pass_straight_through(self):
        packet = {"stage": "screen"}
        self.assertIs(self.review(packet), self.decide.return_value)
        self.decide.assert_called_once_with(packet)
        self.profile.assert_not_called()
        self.report.assert_not_called()

    def test_abstention_skips_profiling(self):
        self.decide.return_value = {}
        self.assertEqual(self.review(self.packet), {})
        self.profile.assert_not_called()

    def test_every_full_source_requires_exact_approval(self):
        self.packet["candidates"]["C2"] += "\n"
        self.assertEqual(self.review(self.packet), self.vote)
        self.profile.assert_not_called()
        self.assertEqual(self.report.call_args.args[0]["action"], "keep")

    def test_mismatched_review_context_cannot_trigger_profile(self):
        for field, value in (
            ("problem", "Different problem"),
            ("family", "gr"),
            ("task_id", "other"),
            ("through", 4),
        ):
            packet = deepcopy(self.packet)
            packet["state"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.review(packet)
        self.profile.assert_not_called()

    def test_profile_failure_retains_vote_and_records_error(self):
        self.profile.side_effect = RuntimeError("synthetic failure")
        self.assertEqual(self.review(self.packet), self.vote)
        self.profile.assert_called_once_with(self.task, self.packet["candidates"])
        trace = self.report.call_args.args[0]
        self.assertEqual(trace["action"], "keep")
        self.assertEqual(trace["error"], "RuntimeError")
        self.assertEqual(trace["vote"], self.vote)

    def test_callback_cannot_replace_approved_sources(self):
        def decide(packet):
            packet["candidates"]["C1"] = "# replaced"
            return self.vote

        self.decide.side_effect = decide
        self.profile.return_value = {
            "C1": seeds(*[(0.1, 0.1)] * 3),
            "C2": seeds(*[(0.2, 0.2)] * 3),
        }
        original = deepcopy(self.packet)
        self.assertEqual(self.review(self.packet)["order"], ["C2", "C1"])
        self.profile.assert_called_once_with(self.task, original["candidates"])
        self.assertEqual(self.packet, original)
        trace = self.report.call_args.args[0]
        self.assertEqual(trace["action"], "promote")
        self.assertEqual(trace["programs"], self.digests)
        self.assertEqual(trace["vote"]["order"], ["C1", "C2"])


@unittest.skipUnless(HAS_TORCH, "Requires PyTorch")
class PublicDiagnosticTest(unittest.TestCase):
    def test_never_fits_or_reads_validation(self):
        from benchmark.autoresearch import engine

        task = SimpleNamespace(
            id="synthetic", family="dnn", suite="discovery", metric="ndcg@10"
        )
        x = torch.randn(280, 16, 3)
        initial = x.clone()
        y = torch.arange(len(x)) % 16
        instances = []

        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(3, 1, bias=False)
                self.inputs = []

            def forward(self, batch):
                self.inputs.append(batch.clone())
                return self.linear(batch).squeeze(-1)

        def build(*args):
            net = Net()
            instances.append((net, net.linear.weight.detach().clone()))
            return net

        rng = torch.random.get_rng_state()
        with (
            patch.object(engine, "public_data", return_value=(x, y)) as data,
            patch.object(engine, "build", side_effect=build),
            patch.object(engine, "evaluate", side_effect=AssertionError("No fits")),
        ):
            report = agreement.profile(task, {"X": "synthetic", "Y": "same"})
        data.assert_called_once_with(task.id, "train")
        self.assertEqual(report["X"], report["Y"])
        self.assertEqual(len(instances), 6)
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertTrue(torch.equal(initial, x))
        for net, w in instances:
            self.assertIsNone(net.linear.weight.grad)
            self.assertTrue(torch.equal(net.linear.weight, w))
            self.assertEqual(len(net.inputs), 4)
            self.assertTrue(torch.equal(torch.cat(net.inputs), initial[:256]))
