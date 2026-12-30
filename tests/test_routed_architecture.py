"""Exercise routing on synthetic slates and histories with two local experts."""

from importlib.util import find_spec
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

from examples.researchers.evidence_blocks import routing

ML = all(find_spec(k) for k in ("torch", "numpy", "scipy", "sklearn"))
if ML:
    import torch

    from benchmark.autoresearch import engine


EXPERT = """def build(task):
    import torch
    from torch import nn

    class Expert(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.ones(()))

        def forward(self, x):
            if task.family == "dnn":
                return self.scale * x[..., 4 + {channel}] + 7
            groups, slots, events = x.split((8, 8, 4), -1)
            visits = slots * events[..., {channel}, None]
            return self.scale * (groups.transpose(1, 2) @ visits).flatten(1)

    return Expert()
"""
PRIMARY, ALTERNATIVE = (EXPERT.format(channel=i) for i in (0, 1))


class CompositionTests(TestCase):
    def test_reject_unknown_family_mode_and_duplicate_expert(self):
        with self.assertRaises(ValueError):
            routing.compose("sets", PRIMARY, ALTERNATIVE)
        with self.assertRaises(ValueError):
            routing.compose("dnn", PRIMARY, ALTERNATIVE, mode="unknown")
        with self.assertRaises(ValueError):
            routing.compose("gr", PRIMARY, "# Same implementation\n" + PRIMARY)

    def test_composition_does_not_execute_experts(self):
        source = 'raise AssertionError("executed during composition")\n' + PRIMARY
        routing.compose("dnn", source, ALTERNATIVE)


def build(family, **options):
    source = routing.compose(family, PRIMARY, ALTERNATIVE, **options)
    return engine.build(SimpleNamespace(family=family), {"source": source})


def examples(family):
    # Include a tie, then two examples with different confident experts.
    if family == "dnn":
        x = torch.zeros(3, 16, 8)
        x[1, 0, 4], x[1, 1, 5] = 4, 1
        x[2, 3, 4], x[2, 4, 5] = 2, 5
        order = torch.arange(16).roll(5)
        return x, x[:, order], order

    x = torch.zeros(3, 12, 20)
    i = torch.arange(12)
    x[:, i, i % 8] = x[:, i, 8 + i // 8] = 1
    x[1, 0, 16], x[1, 1, 17] = 4, 1
    x[2, 3, 16], x[2, 4, 17] = 2, 5
    groups, slots = torch.arange(8).flip(0), torch.arange(8).roll(3)
    renamed = torch.cat((x[..., groups], x[..., 8 + slots], x[..., 16:]), -1)
    return x, renamed, (8 * groups[:, None] + slots).flatten()


@skipUnless(ML, "Requires CPU architecture dependencies")
class RoutedArchitectureTests(TestCase):
    def step(self, model, x):
        # On the second example the first expert favors item zero.
        loss = -model(x).log_softmax(-1)[1, 0]
        loss.backward()
        for expert in (model.base, model.branch):
            self.assertGreater(expert.scale.grad.abs().item(), 0)
        with torch.no_grad():
            for p in model.parameters():
                self.assertTrue(torch.isfinite(p.grad).all())
                p.add_(p.grad, alpha=-0.1)

    def check_mixture(self, model, family, x):
        a, b = model.base(x), model.branch(x)
        weights = model.weights(x, a, b)
        self.assertEqual(weights.shape, (len(x), 2))
        self.assertTrue((weights >= 0).all())
        torch.testing.assert_close(weights.sum(-1), torch.ones(len(x)))
        y = model(x)
        self.assertEqual(y.shape, (len(x), 16 if family == "dnn" else 64))
        self.assertTrue(torch.isfinite(y).all())
        scores = torch.stack((a, b), dim=1)
        if family == "dnn":
            centered = scores - scores.mean(-1, keepdim=True)
            torch.testing.assert_close(y, (weights[..., None] * centered).sum(1))
        else:
            probs = (weights[..., None] * scores.softmax(-1)).sum(1)
            torch.testing.assert_close(y.exp(), probs)
        return y, weights

    def test_fixed_and_adaptive_start_with_the_same_equal_mixture(self):
        for family in ("dnn", "gr"):
            with self.subTest(family=family):
                x, _, _ = examples(family)
                fixed = build(family, mode="fixed")
                control, weights = self.check_mixture(fixed, family, x)
                torch.testing.assert_close(weights, torch.full((len(x), 2), 0.5))
                y, initial = self.check_mixture(build(family), family, x)
                torch.testing.assert_close(initial, weights)
                torch.testing.assert_close(y, control)
                self.step(fixed, x)
                _, after = self.check_mixture(fixed, family, x)
                torch.testing.assert_close(after, weights)

    def test_learned_routes_are_conditional_local_and_invariant_to_renaming(self):
        for family in ("dnn", "gr"):
            with self.subTest(family=family), torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(37)
                x, renamed, order = examples(family)
                model = build(family)
                self.step(model, x)
                y, weights = self.check_mixture(model, family, x)
                self.assertFalse(torch.allclose(weights[1], weights[2]))
                for i, row in enumerate(x.split(1)):
                    single, route = self.check_mixture(model, family, row)
                    torch.testing.assert_close(single[0], y[i])
                    torch.testing.assert_close(route[0], weights[i])
                other, route = self.check_mixture(model, family, renamed)
                torch.testing.assert_close(route, weights)
                torch.testing.assert_close(other, y[:, order])

    def test_retrieval_keeps_finite_log_probabilities_for_rare_items(self):
        x, _, _ = examples("gr")
        x[..., 16:] *= 1000
        self.check_mixture(build("gr"), "gr", x)

    def test_probe_requires_ranking_gradients_on_unlabeled_training_inputs(self):
        for family in ("dnn", "gr"):
            task = SimpleNamespace(family=family, id="synthetic")
            x, _, _ = examples(family)
            source = routing.compose(family, PRIMARY, ALTERNATIVE)
            with (
                self.subTest(family=family),
                patch.object(engine, "public_data") as data,
            ):
                data.return_value = (x, None)
                result = routing.probe(task, source)
                data.assert_called_once_with(task.id, "train")
                for name in ("base", "branch", "route"):
                    self.assertGreater(result["gradients"][name], 0)
                data.return_value = (x[:1], None)
                with self.assertRaises(ValueError):
                    routing.probe(task, source)

    def test_two_trainable_experts_may_initially_agree(self):
        x, _, _ = examples("dnn")
        x[..., 5] = x[..., 4]
        task = SimpleNamespace(family="dnn", id="matched")
        source = routing.compose("dnn", PRIMARY, ALTERNATIVE)
        with patch.object(engine, "public_data", return_value=(x, None)):
            gradients = routing.probe(task, source)["gradients"]
        self.assertEqual(gradients["route"], 0)
        self.assertGreater(gradients["base"], 0)
        self.assertGreater(gradients["branch"], 0)
