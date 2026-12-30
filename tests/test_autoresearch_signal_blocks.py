"""Check operator identity and numerical properties without fitting any model."""

import ast
import json
import re
import unittest
from importlib.util import find_spec
from pathlib import Path

from examples.researchers import expanded_ranked, ranked_blocks, reserve, signal_blocks

HAS_ML = all(find_spec(name) for name in ("numpy", "torch", "scipy", "sklearn"))


class SignalBlockTests(unittest.TestCase):
    def test_anchors_and_citations(self):
        ids = {
            r["id"]
            for r in json.loads((expanded_ranked.DATA / "mechanisms.json").read_text())
        }
        expected = {t for t in ranked_blocks.BLOCKS if t.split(".")[1] in ("dnn", "gr")}
        self.assertEqual(expected, set(signal_blocks.BLOCKS))
        self.assertEqual(len(expected), 14)
        for task in expected:
            a, b = signal_blocks.implementations(task)
            self.assertEqual(a.card, b.card)
            self.assertNotEqual(
                ast.dump(ast.parse(a.source)), ast.dump(ast.parse(b.source))
            )
            self.assertNotRegex(b.source, r"\b(?:gh|ds|dx)-[a-z]")
        for family in ("dnn", "gr"):
            code = Path(signal_blocks.__file__).with_name(family + ".py").read_text()
            citations = set(re.findall(r"\b(?:gh|ds|dx)-[a-z0-9-]+", code))
            self.assertGreaterEqual(len(citations), 6)
            self.assertFalse(citations - ids)
        with self.assertRaises(ValueError):
            signal_blocks.implementations("discovery.unknown.task")

    @unittest.skipUnless(HAS_ML, "Requires the CPU benchmark environment")
    def test_numerical_contracts(self):
        import torch

        from benchmark.autoresearch import challenge, engine
        from examples.researchers import agent_run

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(83)
            for tid, (block,) in signal_blocks.BLOCKS.items():
                task = engine.TASKS[tid]
                run = challenge.start(task)
                state = agent_run._state(run, ["incumbent"], [])[0]
                x = engine.public_data(tid, "train")[0][:7].clone()
                for mode in ("direct", "residual"):
                    with self.subTest(tid=tid, mode=mode):
                        source = reserve.compose(state, block, mode)
                        agent_run.probe(task, source)
                        net = engine.build(task, {"source": source}).eval()
                        pred = net(x)
                        self.assertTrue(torch.isfinite(pred).all())
                        torch.testing.assert_close(net(x[:1]), pred[:1])
                        if task.family == "gr":
                            torch.testing.assert_close(
                                pred.logsumexp(-1), torch.zeros(len(x))
                            )
                        elif mode == "direct":
                            # Exercise equivariance with a nonzero head as well.
                            torch.nn.init.normal_(net.correction.readout.weight)
                            perm = torch.randperm(x.size(1))
                            torch.testing.assert_close(
                                net(x[:, perm]), net(x)[:, perm], atol=4e-5, rtol=2e-5
                            )
