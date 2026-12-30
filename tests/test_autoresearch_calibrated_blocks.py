"""Check the opt-in architecture bank without changing the ranked baseline."""

import unittest
from collections import Counter
from importlib.util import find_spec

from examples.researchers import calibrated_blocks, grounding, ranked_blocks, reserve

HAS_ML = all(find_spec(name) for name in ("torch", "numpy", "sklearn", "scipy"))
if HAS_ML:
    import torch

    from benchmark.autoresearch import challenge, engine
    from examples.researchers import agent_run


class CalibratedBlockTests(unittest.TestCase):
    def test_paired_opportunities_and_papers(self):
        old = ranked_blocks.BLOCKS
        new = calibrated_blocks.BLOCKS
        self.assertEqual(new.keys(), old.keys())
        self.assertEqual(sum(map(len, new.values())), 37)
        counts = Counter(t.split(".")[1] for t in calibrated_blocks.REVISED)
        self.assertEqual(counts, {"dnn": 5, "gr": 5, "sets": 5})
        for task, blocks in new.items():
            with self.subTest(task=task):
                self.assertEqual([b.card for b in blocks], [b.card for b in old[task]])
                if task not in calibrated_blocks.REVISED:
                    self.assertIs(blocks, old[task])
                    continue
                (block,) = blocks
                self.assertNotEqual(block.name, old[task][0].name)
                self.assertNotEqual(block.source, old[task][0].source)
                self.assertTrue(block.description.strip())
                self.assertIn(block.card, grounding.PAPERS)

    @unittest.skipUnless(HAS_ML, "Requires CPU architecture dependencies")
    def test_composed_variants(self):
        for task_id in sorted(calibrated_blocks.REVISED):
            (block,) = calibrated_blocks.BLOCKS[task_id]
            task = engine.TASKS[task_id]
            leader = challenge.start(task)["trials"][1]["candidate"]
            state = {"family": task.family, "leader": leader}
            second = "blend" if task.family == "sets" else "residual"
            for mode in ("direct", second):
                with self.subTest(task=task_id, mode=mode):
                    # Exercise the blend interface with a trusted public partner.
                    source = reserve.compose(
                        state, block, mode, partner=leader["source"]
                    )
                    check = agent_run.probe(task, source)
                    self.assertLess(check["parameters"] + check["buffers"], 200000)

    @unittest.skipUnless(HAS_ML, "Requires CPU architecture dependencies")
    def test_ties_and_small_bags(self):
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.random.default_generator.manual_seed(491)
            for task_id in sorted(calibrated_blocks.REVISED):
                task = engine.TASKS[task_id]
                if task.family not in {"dnn", "sets"}:
                    continue
                with self.subTest(task=task_id):
                    (block,) = calibrated_blocks.BLOCKS[task_id]
                    source = reserve.compose({"family": task.family}, block, "direct")
                    net = engine.build(task, {"source": source}).eval()
                    net.correction.readout.weight.normal_()
                    x = engine.public_data(task_id, "train")[0][:5].clone()
                    if task.family == "sets":
                        for n in (1, 2, 3, 7):
                            bag = x[:, :n]
                            y = net(bag)
                            self.assertTrue(torch.isfinite(y).all())
                            torch.testing.assert_close(net(bag.flip(1)), y)
                    else:
                        x[:, 1::2] = x[:, ::2]
                        perm = torch.randperm(x.shape[1])
                        y = net(x)
                        torch.testing.assert_close(y[:, 1::2], y[:, ::2])
                        torch.testing.assert_close(net(x[:, perm]), y[:, perm])
