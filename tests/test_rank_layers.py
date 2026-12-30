"""Validate the two family-wide layer choices without importing Torch."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from examples.researchers import expanded_ranked, rank_layers, ranked_blocks


class LayerIntegrationTests(TestCase):
    def test_isolated_extension(self):
        for task_id in ranked_blocks.BLOCKS:
            family = task_id.split(".")[1]
            if family not in ("dnn", "gr"):
                with self.assertRaises(ValueError):
                    rank_layers.implementation(task_id)
                continue
            with self.subTest(task=task_id):
                (base,) = ranked_blocks.BLOCKS[task_id]
                op = rank_layers.implementation(task_id)
                self.assertEqual(op.card, base.card)
                self.assertNotEqual(op.name, base.name)
                ref = "ds-softsort-anchor" if family == "dnn" else "gh-explore-mask"
                self.assertIn(ref, op.description)
                self.assertIn("local hypothesis", op.description)
                self.assertEqual(expanded_ranked.implementations(task_id), (base,))

    def test_reject_missing_ambiguous_or_changed_citation(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "mechanisms.json"
            ref = rank_layers._reference("dnn", expanded_ranked.DATA)
            for rows in ([], [ref, ref], [dict(ref, url="https://example.org")]):
                path.write_text(json.dumps(rows), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "implementation reference"):
                    rank_layers.implementation(
                        "discovery.dnn.compatibility", data=folder
                    )
