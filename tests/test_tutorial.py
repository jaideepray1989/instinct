"""Check that the procedural example is grounded and reproducible offline."""

import unittest
from pathlib import Path

from modelgrove import ExperimentMemory
from modelgrove.graph import CATALOG, indexes, load, verify
from modelgrove.tutorial import (
    causal_mask,
    learning_rate,
    normalize,
    recent_history,
    valid_keys,
    validation,
)


class Tutorial(unittest.TestCase):
    def test_real_citations(self):
        root = Path(__file__).resolve().parents[1]
        self.assertFalse((root / "modelgrove/assets").exists())
        for name in CATALOG:
            g = load(name)
            self.assertEqual(verify(g, root), 1)
            _, refs = indexes(g)
            self.assertEqual(len(refs), 5)
            for card in g["evidence"].values():
                self.assertTrue(card["limit"])
                for span in card["spans"]:
                    self.assertEqual(span["path"], "modelgrove/tutorial.py")
                    self.assertEqual(span["sha256"], g["commit"])

    def test_validation_is_paired_and_recomputable(self):
        with ExperimentMemory() as db:
            db.seed()
            self.assertEqual(db.stats()["runs"], 12)
            for run in {t.run for t in db.records()}:
                baseline, *edits = db.records(run=run)
                scores = validation(baseline.seed, baseline.model, baseline.dataset)
                self.assertIsNone(baseline.baseline)
                self.assertEqual({t.baseline for t in edits}, {baseline.id})
                self.assertEqual(
                    {t.config["edit"]: t.score for t in [baseline, *edits]}, scores
                )
                self.assertTrue(all(0 <= value <= 1 for value in scores.values()))

    def test_no_dataset_crossover(self):
        with ExperimentMemory() as db:
            db.seed()
            other = list(db.records(exclude_dataset="synthetic-tail"))
            self.assertEqual(len(other), 30)
            self.assertTrue(all(t.dataset == "synthetic-head" for t in other))

    def test_attention_primitives(self):
        self.assertEqual(causal_mask(1, 3), [True, True, False])
        self.assertEqual(valid_keys([0, 2, 2, 0], 0), [False, True, True, False])
        self.assertEqual(recent_history([1, 2, 3], 2), [2, 3])
        with self.assertRaises(ValueError):
            recent_history([1], 0)
        self.assertEqual(normalize([0.0, 0.0]), [0.0, 0.0])
        self.assertAlmostEqual(normalize([-3.0, 3.0])[0], -1.0, places=6)
        self.assertEqual(
            [learning_rate(s, 0.02, 2) for s in range(3)], [0.01, 0.02, 0.02]
        )

    def test_seed_without_network_or_encoder(self):
        from unittest.mock import patch

        with (
            patch(
                "socket.socket.connect", side_effect=AssertionError("network access")
            ),
            patch(
                "modelgrove.search.Vectors.encode",
                side_effect=AssertionError("encoder"),
            ),
            ExperimentMemory() as db,
        ):
            self.assertEqual(db.seed()["inserted"], 60)
            self.assertEqual(db.seed()["skipped"], 60)
