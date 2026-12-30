"""Check composition decisions and score semantics without training any models."""

from copy import deepcopy
from importlib.util import find_spec
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

from examples.researchers import agent, planning, reserve
from examples.researchers.evidence_blocks import composition, events, slate

ML = all(find_spec(k) for k in ("numpy", "torch", "scipy", "sklearn"))
if ML:
    import torch

    from benchmark.autoresearch import engine


def draft(i):
    return {
        "idea": f"Proposal {i}",
        "hypothesis": f"Try {i}",
        "source": f"def build(task): return model_{i}()",
    }


PASS = {
    "task_fit": True,
    "plan_fit": True,
    "mechanism_fit": True,
    "reason": "Compatible scores.",
}


class AttachmentTests(TestCase):
    def setUp(self):
        self.task = SimpleNamespace(family="dnn", problem="Rank the items.")
        self.opening = [draft(3), draft(4)]
        self.state = {
            "problem": self.task.problem,
            "family": self.task.family,
            "metric": "ndcg@10",
            "minimum_gain": 0.005,
            "through": 6,
            "programs": [agent.program_key(draft(i)["source"]) for i in range(2, 7)],
            "leader": dict(draft(5), trial=5, score=0.75),
            "observations": [
                {"trial": i, "gains_vs_current_leader": [-0.02, -0.01]}
                for i in range(3, 7)
            ],
        }
        self.bank = reserve.Bank(self.task.problem, self.state["programs"][0], {}, {})
        for i, mode in enumerate(("direct", "residual"), 7):
            source = draft(i)["source"]
            self.bank.candidates["deepsets." + mode] = {
                "source": source,
                "plan": {
                    "card": "deepsets",
                    "block": "ds-prototype-loo",
                    "mode": mode,
                    "target": "fixed_lead",
                    "change": "Pool other rows.",
                    "evidence": "Slate.",
                },
                "grounding": {
                    "anchor": 2,
                    "mechanism_record": {"id": "ds-prototype-loo"},
                    "adaptation": {
                        "description": "Compare with rivals.",
                        "program_key": agent.program_key(source),
                    },
                },
            }

    def attach(self, decide):
        return composition.attach(
            self.task, self.bank, self.state, self.opening, decide
        )

    def test_partner_uses_strict_seed_dominance_or_missing_fit(self):
        for i, target in enumerate(planning.ROLES):
            for gains, expected in [
                ([-0.02, -0.01], 5),
                ([-0.02, 0], 3 + i),
                ([0.01, -0.02], 3 + i),
                ([], 5),
            ]:
                with self.subTest(target=target, gains=gains):
                    self.state["observations"][i]["gains_vs_current_leader"] = gains
                    self.assertEqual(
                        composition.partner(self.state, self.opening, target),
                        (expected, draft(expected)["source"]),
                    )

    def test_reject_stale_evidence_and_modified_code(self):
        row = self.state["observations"][0]
        for gains in ([0.0], [0.0, float("nan")]):
            row["gains_vs_current_leader"] = gains
            with self.assertRaises(ValueError):
                self.attach(self.fail)
        row["gains_vs_current_leader"] = [-0.01, -0.01]
        with self.assertRaises(ValueError):
            composition.partner(self.state, self.opening[::-1], "fixed_lead")
        self.bank.candidates["deepsets.residual"]["source"] = draft(42)["source"]
        with self.assertRaises(ValueError):
            self.attach(self.fail)

    def test_composition_requires_both_original_admissions(self):
        del self.bank.candidates["deepsets.direct"]
        bank, trace = self.attach(self.fail)
        self.assertEqual(bank, self.bank)
        self.assertEqual(trace["action"], "unchanged")

    def test_invalid_or_negative_attachment_filter_prevents_probing(self):
        for vote in (
            {},
            dict(PASS, task_fit=1),
            dict(PASS, plan_fit=False),
            dict(PASS, source="unknown"),
            dict(PASS, reason=" "),
        ):
            with self.subTest(vote=vote), patch.object(composition, "probe") as probe:
                bank, trace = self.attach(lambda _, vote=vote: vote)
                probe.assert_not_called()
                self.assertEqual(trace["action"], "omit")
                self.assertEqual(set(bank.candidates), {"deepsets.direct"})

    def test_mixture_binds_target_and_actual_parent_separately(self):
        original = deepcopy(self.bank)

        def decide(packet):
            self.assertEqual(packet["stage"], "attachment")
            self.assertEqual(set(packet["plans"]), set(planning.ROLES))
            self.assertEqual(packet["partner_trial"], 5)
            self.assertIn("model_5()", packet["source"])
            return PASS

        with patch.object(composition, "probe", return_value={}) as probe:
            bank, trace = self.attach(decide)
        self.assertEqual(self.bank, original)
        self.assertEqual(set(bank.candidates), {"deepsets.direct", "deepsets.mixture"})
        mixed = bank.candidates["deepsets.mixture"]
        probe.assert_called_once_with(self.task, mixed["source"])
        proof = mixed["grounding"]
        self.assertEqual((proof["design_anchor"], proof["anchor"]), (2, 6))
        self.assertEqual(proof["mechanism_record"]["id"], "ds-prototype-loo")
        info = trace["attachment"]
        self.assertEqual(proof["attachment"], info)
        self.assertEqual((info["target"], info["parent"]), ("fixed_lead", 5))
        self.assertEqual(info["parent_key"], self.state["programs"][3])
        self.assertEqual(info["direct_key"], agent.program_key(draft(7)["source"]))
        self.assertEqual(info["program_key"], agent.program_key(mixed["source"]))
        self.assertEqual(proof["adaptation"]["program_key"], info["program_key"])

    def test_screened_independent_operator_has_no_paper_claim(self):
        self.bank.trace["fallback"] = {"proposal": {"target": "replaceable_backup"}}
        self.state["observations"][1]["gains_vs_current_leader"] = [-0.02, 0.01]
        for c in self.bank.candidates.values():
            c["plan"] = {
                "card": "none",
                "block": "independent",
                "mode": c["plan"]["mode"],
            }
            c["independent_hypothesis"] = "Learn a small correction."
            c["grounding"] = {
                "origin": "independent",
                "adaptation": c["grounding"]["adaptation"],
            }
        with patch.object(composition, "probe", return_value={}):
            bank, trace = self.attach(lambda _: PASS)
        mixed = bank.candidates["independent.mixture"]
        self.assertEqual(trace["attachment"]["parent"], 4)
        self.assertEqual(mixed["grounding"]["origin"], "independent")
        self.assertNotIn("paper", mixed["grounding"])
        self.assertIn("T4", mixed["independent_hypothesis"])

    def test_behavior_failure_preserves_last_pair(self):
        pair = (draft(9), draft(10))

        def decide(p):
            self.assertEqual(p["stage"], "attachment")
            return PASS

        with (
            patch.object(composition, "probe", return_value={}),
            patch.object(
                composition.diversity,
                "profile",
                side_effect=RuntimeError("Unavailable"),
            ),
        ):
            selected, trace = composition.select(
                self.task, self.bank, self.state, self.opening, pair, decide=decide
            )
        self.assertEqual(selected, pair)
        self.assertEqual(trace["action"], "keep")
        self.assertIn("Unavailable", trace["reason"])


@skipUnless(ML, "Requires CPU architecture dependencies")
class CombinationTests(TestCase):
    def build(self, family, blocks):
        sources = [
            reserve.compose({"family": family}, block, "direct") for block in blocks
        ]
        source = composition.combine(family, *sources)
        task = SimpleNamespace(id="synthetic", family=family)
        return engine.build(task, {"source": source}).eval()

    def test_center_utilities_before_dnn_blending(self):
        x = torch.randn((4, 16, 8), generator=torch.Generator().manual_seed(712))
        model = self.build("dnn", slate.BLOCKS[:2])

        def utility(logits):
            return (logits - logits.mean(-1, keepdim=True)) / (
                1 + logits.var(-1, correction=0, keepdim=True)
            ).sqrt()

        y = model(x)
        a, b = utility(model.base(x)), utility(model.branch(x))
        torch.testing.assert_close(y, 0.8 * a + 0.2 * b)
        torch.testing.assert_close(model(x.flip(1)), y.flip(1))
        (y * (a - b).detach()).sum().backward()
        self.assertGreater(model.gate.grad.abs().item(), 0)
        self.assertGreater(model.temperature.grad.abs().item(), 0)

    def test_gr_mixes_probabilities_with_disagreeing_top_items(self):
        x = torch.zeros((1, 12, 20))
        for i in range(12):
            x[0, i, i % 8] = x[0, i, 8 + i // 8] = 1
        x[0, 2, 16] = 4
        x[0, 2, 17] = 1
        model = self.build("gr", events.BLOCKS[1:3])
        a, b = model.base(x), model.branch(x)
        self.assertNotEqual(a.argmax().item(), b.argmax().item())
        probs = model(x).exp()
        torch.testing.assert_close(probs.sum(-1), torch.ones(1))
        torch.testing.assert_close(probs, 0.8 * a.exp() + 0.2 * b.exp())
        self.assertFalse(torch.allclose(probs, (0.8 * a + 0.2 * b).softmax(-1)))
        probs[0, b.argmax()].backward()
        self.assertGreater(model.gate.grad.item(), 0)
