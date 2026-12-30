"""Check the SoftSort layer on synthetic slates without fitting a model."""

from importlib.util import find_spec
from unittest import TestCase, skipUnless

from examples.researchers import reserve
from examples.researchers.rank_layers import dnn
from examples.researchers.ranked_blocks.dnn import BLOCKS

HAS_ML = all(find_spec(name) for name in ("torch", "numpy", "scipy", "sklearn"))
if HAS_ML:
    import torch

    from benchmark.autoresearch import engine


def build(block, mode="direct"):
    state = {
        "family": "dnn",
        "leader": {"source": "def build(task):\n    return lambda x: x[..., 4]"},
    }
    return engine.build(None, {"source": reserve.compose(state, block, mode)})


class RankLayerTests(TestCase):
    def test_preserves_paper_and_marks_local_change(self):
        for task_id, (original,) in BLOCKS.items():
            with self.subTest(task_id=task_id):
                block = dnn.block(task_id)
                self.assertEqual(block.card, original.card)
                self.assertNotEqual(block.name, original.name)
                self.assertIn("ds-softsort-anchor", block.description)
                self.assertIn("local adaptation", block.description)


@skipUnless(HAS_ML, "Requires the CPU benchmark environment")
class SoftSortTests(TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.random.default_generator.manual_seed(123)
        query = torch.randn(3, 1, 4).expand(-1, 16, -1)
        self.x = torch.cat((query, torch.randn(3, 16, 4)), -1)

    def test_initial_identity_and_gradients_in_both_attachments(self):
        for tid, (original,) in BLOCKS.items():
            for mode in ("direct", "residual"):
                with self.subTest(tid=tid, mode=mode):
                    base = build(original, mode)
                    net = build(dnn.block(tid), mode)
                    layer = net.correction
                    self.assertEqual(layer.rank_gate.shape, ())
                    self.assertEqual(layer.rank_gate.item(), 0)
                    out = net(self.x)
                    self.assertTrue(torch.equal(out, base(self.x)))
                    direction = torch.randn_like(out)
                    (out * direction).sum().backward()
                    self.assertGreater(layer.readout.weight.grad.abs().max(), 0)

                    # The frozen originals start with a zero head. Open it to
                    # check exact identity and the gradient to the new scalar.
                    with torch.no_grad():
                        base.correction.readout.weight.normal_(std=0.1)
                    diff = net.load_state_dict(base.state_dict(), strict=False)
                    self.assertEqual(diff.missing_keys, ["correction.rank_gate"])
                    self.assertFalse(diff.unexpected_keys)
                    raw = base(self.x)
                    self.assertTrue(torch.equal(net(self.x), raw))
                    (grad,) = torch.autograd.grad(
                        (net(self.x) * direction).sum(), layer.rank_gate
                    )
                    self.assertTrue(torch.isfinite(grad))
                    self.assertGreater(grad.abs(), 0)
                    with torch.no_grad():
                        layer.rank_gate.fill_(0.6)
                        self.assertFalse(torch.allclose(net(self.x), raw))

    def test_permutations_ties_and_constant_coordinates(self):
        self.x[:, 1::2] = self.x[:, ::2]
        self.x[:, :, 7] = 2.0
        self.x[0, :, 4:] = 1.0
        order = torch.randperm(16)
        for tid in BLOCKS:
            with self.subTest(tid=tid):
                net = build(dnn.block(tid))
                with torch.no_grad():
                    net.correction.rank_gate.fill_(-0.7)
                    net.correction.readout.weight.normal_(std=0.1)
                x = self.x.clone().requires_grad_()
                out = net(x)
                torch.testing.assert_close(out[:, ::2], out[:, 1::2])
                torch.testing.assert_close(net(x[:, order]), out[:, order])
                torch.testing.assert_close(net(x[:1]), out[:1])
                out.square().mean().backward()
                self.assertTrue(torch.isfinite(x.grad).all())
                self.assertTrue(torch.isfinite(net.correction.rank_gate.grad))

    def test_percentiles_keep_mean_and_spread(self):
        layer = build(dnn.block("discovery.dnn.compatibility")).correction
        item = self.x[..., 4:]
        with torch.no_grad():
            layer.rank_gate.fill_(20)
            calibrated = layer.calibrate(item)
        torch.testing.assert_close(calibrated.mean(1), item.mean(1))
        torch.testing.assert_close(calibrated.std(1), item.std(1))
        torch.testing.assert_close(calibrated.argsort(1), item.argsort(1))

    def test_active_gate_can_reverse_a_winner(self):
        layer = build(dnn.block("discovery.dnn.compatibility")).correction
        query = torch.tensor([1.0, 1.0, 0.0, 0.0]).expand(16, -1)
        items = torch.tensor([[6, 0], [2, 2]] + [[0, 1]] * 14)
        x = torch.cat((query, items, torch.zeros(16, 2)), -1)[None]
        with torch.no_grad():
            layer.expand.weight.fill_(1.0)
            layer.readout.weight.fill_(1.0 / 64)
            self.assertEqual(layer(x).argmax(), 0)
            layer.rank_gate.fill_(1.0)
            self.assertEqual(layer(x).argmax(), 1)
