"""Contract and regression tests for transfer ranking and paired selection."""

import unittest
from collections import Counter
from importlib.util import find_spec

from examples.researchers import ranked_blocks, reserve, transfer_blocks
from examples.researchers.transfer_blocks.selection import promotion, shortlist

HAS_ML = all(find_spec(name) for name in ("torch", "numpy", "sklearn", "scipy"))
if HAS_ML:
    import torch

    from benchmark.autoresearch import challenge, engine
    from examples.researchers import agent_run


def trial(i, a, b):
    return {
        "trial": i,
        "eligible": True,
        "candidate": {"id": i},
        "gain": (a + b) / 2,
        "validation": {
            "parameters": 10,
            "buffers": 0,
            "fits": [{"seed": 7, "score": a}, {"seed": 9, "score": b}],
        },
    }


class TransferTests(unittest.TestCase):
    def test_seed_matching_and_boundary(self):
        leader = trial(2, 0.75, 0.70)
        contender = trial(8, 0.74, 0.73)
        contender["validation"]["fits"].reverse()
        self.assertTrue(promotion(leader, contender)["admit"])
        self.assertFalse(promotion(leader, trial(7, 0.74, 0.72))["admit"])
        self.assertFalse(promotion(leader, trial(8, 0.75, 0.70))["admit"])
        for bad in (7, 42):
            contender["validation"]["fits"][0]["seed"] = bad
            with self.assertRaises(ValueError):
                promotion(leader, contender)

    def test_catalog_budget_and_review_scope(self):
        self.assertEqual(transfer_blocks.BLOCKS.keys(), ranked_blocks.BLOCKS.keys())
        self.assertEqual(sum(map(len, transfer_blocks.BLOCKS.values())), 37)
        counts = Counter(t.split(".")[1] for t in transfer_blocks.REVISED)
        self.assertEqual(counts, {"dnn": 5, "gr": 5})
        original = {"stage": "review", "instructions": "Rank anonymously."}
        for t, blocks in transfer_blocks.BLOCKS.items():
            current = ranked_blocks.BLOCKS[t]
            self.assertEqual([b.card for b in current], [b.card for b in blocks])
            packet = transfer_blocks.reviewer(t, dict)(original)
            if t in transfer_blocks.REVISED:
                self.assertNotEqual(current[0].source, blocks[0].source)
                self.assertIn("transfer risk", packet["instructions"])
            else:
                self.assertIs(blocks, current)
                self.assertEqual(packet, original)
        self.assertEqual(original["instructions"], "Rank anonymously.")

    @unittest.skipUnless(HAS_ML, "Requires the CPU benchmark")
    def test_last_pair_competes_against_frozen_leader(self):
        task = engine.TASKS["discovery.dnn.scarcity"]
        history = [trial(k, 0.5, 0.5) for k in range(1, 6)]
        history += [trial(6, 0.7, 0.7), trial(7, 0.71, 0.71), trial(8, 0.67, 0.76)]
        self.assertEqual(shortlist(task, history)["selected"], 7)
        history[6]["eligible"] = False
        self.assertEqual(shortlist(task, history)["selected"], 6)
        other = engine.TASKS["discovery.sets.range"]
        self.assertEqual(shortlist(other, history)["selected"], 8)
        with self.assertRaises(ValueError):
            shortlist(task, history[:-1])

    @unittest.skipUnless(HAS_ML, "Requires the CPU benchmark")
    def test_new_programs_and_duplicate_items(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(124)
            for t in sorted(transfer_blocks.REVISED):
                task = engine.TASKS[t]
                leader = challenge.start(task)["trials"][1]["candidate"]
                state = {"family": task.family, "leader": leader}
                (block,) = transfer_blocks.BLOCKS[t]
                for mode in ("direct", "residual"):
                    with self.subTest(task=t, mode=mode):
                        source = reserve.compose(state, block, mode)
                        check = agent_run.probe(task, source)
                        self.assertLessEqual(
                            check["parameters"] + check["buffers"], 200000
                        )
                        if mode == "residual":
                            continue
                        net = engine.build(task, {"source": source}).eval()
                        x = engine.public_data(t, "train")[0][:8].clone()
                        with torch.no_grad():
                            net.correction.readout.weight.normal_(0, 0.1)
                            x[:, 1::2] = x[:, ::2]
                            y = net(x)
                            self.assertTrue(torch.isfinite(y).all())
                            if task.family == "dnn":
                                torch.testing.assert_close(y[:, ::2], y[:, 1::2])
                            else:
                                torch.testing.assert_close(
                                    y.exp().sum(-1), torch.ones(len(y))
                                )
