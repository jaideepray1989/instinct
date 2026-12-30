"""Geometry and trust checks for the slate menu, using artificial tensors."""

from importlib.util import find_spec
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

from core.memory.expanded import ExpandedKnowledge
from examples.researchers import evidence_blocks, expanded_ranked, reserve
from examples.researchers.evidence_blocks.slate import BLOCKS

ML = all(find_spec(k) for k in ("torch", "numpy", "scipy", "sklearn"))
if ML:
    import torch

    from benchmark.autoresearch import engine


class SlateRecords(TestCase):
    def test_mechanisms_are_distinct_and_grounded(self):
        root = expanded_ranked.DATA
        library = ExpandedKnowledge.load(
            root,
            supplement=root / "literature.json",
            mechanisms=root / "mechanisms.json",
        )
        self.assertEqual(len({b.name for b in BLOCKS}), 7)
        for block in BLOCKS:
            record = library.record(block.name)
            self.assertEqual((record["kind"], record["family"]), ("mechanism", "dnn"))
            self.assertIn(block.card, ("dcn", "deepsets"))


@skipUnless(ML, "Requires the CPU architecture environment")
class SlateGeometry(TestCase):
    def setUp(self):
        self.task = SimpleNamespace(family="dnn", id="fixture")
        self.state = {
            "family": "dnn",
            "leader": {"source": "def build(task): return lambda x: x[..., 4]"},
        }
        self.blocks = {b.name: b for b in BLOCKS}
        self.x = torch.randn((8, 16, 8), generator=torch.Generator().manual_seed(29))
        self.x[..., :4] = self.x[:, :1, :4].clone()

    def branch(self, name):
        program = reserve.compose(self.state, self.blocks[name], "direct")
        return engine.build(self.task, {"source": program}).correction

    def test_active_and_zero_start_attachments(self):
        with patch.object(engine, "public_data", return_value=(self.x, None)):
            for block in BLOCKS:
                for mode in ("direct", "residual"):
                    with self.subTest(block=block.name, mode=mode):
                        source = reserve.compose(self.state, block, mode)
                        evidence_blocks.probe(self.task, source)

    def test_prototypes_use_other_rows_and_deviations_favor_outliers(self):
        item = self.x[..., 4:]
        peers = torch.stack(
            [torch.cat((item[:, :i], item[:, i + 1 :]), 1).mean(1) for i in range(16)],
            1,
        )
        center = self.branch("ds-prototype-loo")
        far = self.branch("ds-deepset-center")
        torch.testing.assert_close(center(self.x), -2 * (item - peers).square().sum(-1))
        torch.testing.assert_close(
            far(self.x), (item - item.mean(1, keepdim=True)).square().sum(-1)
        )
        for model in (center, far):
            torch.testing.assert_close(model(self.x), model(self.x + 1))

    def test_leader_excludes_itself_and_tied_leaders_have_no_edge(self):
        model = self.branch("ds-deepset-exclusive")
        with torch.no_grad():
            model.readout.weight[:, 2].zero_()
        x = torch.zeros_like(self.x)
        x[:, 0, 4] = 3
        x[:, 1, 4] = 1
        self.assertTrue((model(x)[:, 0] == 8).all())
        x[:, 1, 4] = 3
        self.assertFalse(model(x).count_nonzero())

    def test_worst_gap_and_positive_importance(self):
        model = self.branch("ds-order-bottleneck")
        x = torch.zeros_like(self.x)
        x[:, 0, 4] = -1
        x[:, 1, 4:] = -0.5
        x[:, 2, 4:] = 1
        torch.testing.assert_close(model(x)[0, :3], torch.tensor([-4.0, -2.0, 1.0]))
        with torch.no_grad():
            model.axes.fill_(-100)
        self.assertTrue((model(x)[:, 0] < model(x)[:, 1]).all())

    def test_cross_geometry_and_learned_secondary_match(self):
        q, item = self.x.chunk(2, -1)
        matches = q * item
        dot = self.branch("ds-taste-mnl")
        torch.testing.assert_close(dot(self.x), 3 * matches.sum(-1))
        peak = self.branch("dx-cross-offdiag")
        torch.testing.assert_close(peak(self.x), 3 * matches.amax(-1))
        with torch.no_grad():
            peak.readout.weight[:, 1].fill_(3)
        torch.testing.assert_close(peak(self.x), dot(self.x))

    def test_learned_symmetric_matrix_matches_dense_cross(self):
        model = self.branch("dx-cross-matrix")
        q, item = self.x.chunk(2, -1)
        torch.testing.assert_close(model(self.x), -2 * (q - item).square().sum(-1))
        with torch.no_grad():
            model.axes.copy_(torch.arange(4))
            model.coupling.fill_(-2)
        a = (
            torch.diag((0.15 * model.axes.tanh()).exp())
            + 0.25 * model.coupling.tanh() / 4
        )
        full = torch.kron(torch.tensor([[1.0, -1.0], [-1.0, 1.0]]), a)
        dense = self.x + self.x * (self.x @ full.T)
        torch.testing.assert_close(model(self.x), -2 * (dense - self.x).sum(-1))
        torch.testing.assert_close(model(self.x), model(torch.cat((item, q), -1)))
