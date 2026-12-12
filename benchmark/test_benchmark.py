"""Offline structural tests. No external data, models or accelerator required."""
import gzip
import hashlib
import json
import unittest
from pathlib import Path

import numpy as np
import torch

from evolve import mutate, replay, search
from models import NextItem
from prepare import split
from protocol import MODELS, REFIT_SEEDS, VALID_SEEDS
from train import metrics


class Checks(unittest.TestCase):
    def test_strict_prefix(self):
        records = [("u", k, t) for t, k in [(1, "a"), (2, "b"), (2, "c"), (3, "d"),
                                            (4, "e"), (4, "f"), (5, "a")]]
        ids, pop, rows, _ = split(records[::-1])
        self.assertEqual(ids, list("abcdef"))
        self.assertEqual(pop.tolist(), [1, 1, 1, 0, 0, 0])
        self.assertEqual([x[-1] for x, _ in rows["train"]], [0, 0])
        self.assertEqual(rows["val"][0][1:], ([0, 1, 2], [3]))
        self.assertEqual(rows["test"][0][1:], ([0, 1, 2, 3], [4, 5]))
        self.assertFalse(set(VALID_SEEDS) & set(REFIT_SEEDS))

    def test_ranking(self):
        hits = np.zeros((3, 10))
        hits[0, 0] = hits[1, 1] = 1
        ndcg, recall, hit = metrics(hits, np.array([1, 2, 12])).T
        self.assertAlmostEqual(ndcg[1], 1 / (np.log2(3)+1))
        np.testing.assert_array_equal(ndcg[[0, 2]], [1, 0])
        np.testing.assert_array_equal(recall, [1, .5, 0])
        np.testing.assert_array_equal(hit, [1, 1, 0])

    def test_recipes(self):
        torch.manual_seed(103)
        fake = {"pop": torch.ones(79), "text": torch.randn(79, 384), "order": torch.randperm(79)}
        hist = torch.randint(0, 79, (4, 20))
        hist[0, :-1] = -1
        for m in MODELS:
            for recipe in range(32):
                model = NextItem(m, recipe, fake)
                out = model(hist)
                self.assertEqual(tuple(out.shape), (4, 79))
                self.assertTrue(torch.isfinite(out).all())
                if m == "gr":
                    self.assertEqual(model.code.unique().numel(), 79)
                    torch.testing.assert_close(out.exp().sum(1), torch.ones(4))
                out[:, 1].sum().backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                    for p in model.parameters()))

    def test_no_future_fitness_access(self):
        visited = []
        def objective(i):
            visited.append(i)
            return (i + 1) / 33
        for j, row in enumerate(search("dnn", "kb", 421, np.zeros(5), objective)):
            self.assertEqual(len(visited), j+1)
            self.assertEqual(len(set(visited)), j+1)
            self.assertEqual(row[3], max(visited))
            self.assertEqual(row[2], visited[-1])
        self.assertEqual(visited[0], 0)
        self.assertEqual(mutate(0, {0}, np.arange(5), np.zeros(32)), 16)

    @unittest.skipUnless(Path("results/lock.json").exists(), "No frozen results")
    def test_replay(self):
        lock = json.loads(Path("results/lock.json").read_text())
        for src, digest in lock["hashes"].items():
            self.assertEqual(hashlib.sha256(Path(src).read_bytes()).hexdigest(), digest, src)
        trace, choices = replay()
        self.assertEqual(choices, lock["finalists"])
        self.assertTrue(gzip.decompress(trace) == gzip.decompress(Path("results/paths.csv.gz").read_bytes()))


if __name__ == "__main__":
    unittest.main()
