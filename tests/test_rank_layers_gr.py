"""Exercise masked Gaussian pointers on synthetic histories with no fitting."""

import unittest
from importlib.util import find_spec

from examples.researchers import reserve
from examples.researchers.rank_layers.gr import block
from examples.researchers.ranked_blocks.gr import BLOCKS

HAS_ML = all(find_spec(name) for name in ("numpy", "torch", "scipy", "sklearn"))
if HAS_ML:
    import torch

    from benchmark.autoresearch import engine


def history(ids):
    items = torch.tensor(ids)
    group = torch.nn.functional.one_hot(items // 8, 8)
    slot = torch.nn.functional.one_hot(items % 8, 8)
    signals = torch.linspace(-1, 1, 4 * len(ids)).view(-1, 4)
    return torch.cat((group, slot, signals), -1).unsqueeze(0)


def build(task, *, residual=False):
    (base,) = BLOCKS[task]
    state = {"family": "gr"}
    parent = reserve.compose(state, base, "direct")
    state["leader"] = {"source": parent}
    mode = "residual" if residual else "direct"
    source = reserve.compose(state, block(task), mode)
    return engine.build(engine.TASKS[task], {"source": source})


class MaskedSourceTests(unittest.TestCase):
    def test_keep_reviewed_scoring_prefix(self):
        for task, (original,) in BLOCKS.items():
            variant = block(task)
            self.assertEqual(variant.card, original.card)
            self.assertNotEqual(variant.name, original.name)
            self.assertIn("gh-explore-mask", variant.description)
            prefix = original.source.split("        attention = log_density")[0]
            self.assertTrue(variant.source.startswith(prefix))
            self.assertNotIn("gh-explore-mask", variant.source)
        with self.assertRaises(ValueError):
            block("discovery.gr.unknown")


@unittest.skipUnless(HAS_ML, "Requires the CPU benchmark environment")
class MaskedPointerTests(unittest.TestCase):
    def test_only_background_changes_after_weight_perturbation(self):
        x = history([0, 0, 9, 10] * 3)
        for task in BLOCKS:
            with self.subTest(task=task):
                net = build(task, residual=True)
                original = net.parent.correction
                masked = net.correction.pointer
                with torch.no_grad():
                    original.readout.weight.fill_(0.03)
                    original.readout.bias.fill_(0.8)
                    masked.load_state_dict(original.state_dict())
                visits = 11 if task.endswith(".comeback") else 12
                odds = visits * 0.8**4
                support = torch.zeros(64, dtype=torch.bool)
                support[[0, 9, 10]] = True
                if task.endswith(".intent-blend"):
                    support[[1, 2, 8]] = True
                expected = net.parent(x).exp() - 1 / (64 * (1 + odds))
                expected[:, ~support] = 1 / ((~support).sum() * (1 + odds))
                torch.testing.assert_close(masked(x).softmax(1), expected)

    def test_repeats_and_excluded_query(self):
        x = history([0] * 5 + [9] * 6 + [63])
        p = build("discovery.gr.comeback")(x).exp()
        # Eleven eligible visits, two copied addresses and 62 discovery bins.
        expected = torch.full_like(p, 1 / (12 * 62))
        expected[0, 0], expected[0, 9] = 5 / 12, 6 / 12
        torch.testing.assert_close(p, expected)

    def test_dual_support_includes_crossed_pairs(self):
        x = history([0, 0, 9, 10] * 3)
        p = build("discovery.gr.intent-blend")(x).exp()
        expected = torch.full_like(p, 1 / (13 * 58))
        for start in (0, 8):
            expected[0, start : start + 3] = torch.tensor([3, 1.5, 1.5]) / 13
        torch.testing.assert_close(p, expected)

    def test_empty_and_full_support_in_one_batch(self):
        net = build("discovery.gr.intent-blend")
        x = history([9 * i for i in range(8)] + [0, 9, 18, 27])
        z = net(torch.cat([x, torch.zeros_like(x)]))
        rates = torch.tensor([2.0] * 4 + [1.0] * 4) / 12
        torch.testing.assert_close(z[0].exp(), torch.outer(rates, rates).flatten())
        torch.testing.assert_close(z[1].exp(), torch.full_like(z[1], 1 / 64))
        z[:, 0].sum().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))

    def test_rare_copy_retains_gradient_below_float32_probability_range(self):
        net = build("discovery.gr.price-fit")
        x = history(range(12))
        x[..., 16] = 0
        x[0, 0, 16] = -15
        with torch.no_grad():
            net.correction.readout.weight[0, 0] = 1
        z = net(x)
        self.assertTrue(torch.isfinite(z).all())
        self.assertLess(z[0, 0], -150)
        self.assertGreater(z[0, 63], z[0, 0])
        (-z[0, 0]).backward()
        self.assertGreater(net.correction.log_focus.grad.abs().sum(), 0)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))

    def test_discovery_only_updates_odds(self):
        net = build("discovery.gr.follow-through")
        (-net(history(range(12)))[0, 63]).backward()
        readout = net.correction.readout
        self.assertGreater(readout.bias.grad.abs().sum(), 0)
        torch.testing.assert_close(
            readout.weight.grad, torch.zeros_like(readout.weight), atol=1e-5, rtol=0
        )

    def test_direct_and_zero_start_residual_gradients(self):
        x = history([0, 9, 10, 19] * 3)
        for task in BLOCKS:
            for residual in (False, True):
                with self.subTest(task=task, residual=residual):
                    net = build(task, residual=residual)
                    z = net(x)
                    self.assertEqual(z.shape, (1, 64))
                    torch.testing.assert_close(z.logsumexp(1), torch.zeros(1))
                    if residual:
                        torch.testing.assert_close(z, net.parent(x))
                    (-z[0, 0]).backward()
                    gradient = net.correction.readout.weight.grad
                    self.assertGreater(gradient.abs().sum(), 0)
                    for p in net.parameters():
                        self.assertTrue(torch.isfinite(p.grad).all())
