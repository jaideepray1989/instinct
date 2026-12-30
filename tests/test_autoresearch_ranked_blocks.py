"""Check the frozen operator inputs against the published candidate digests."""

import ast
import unittest
from importlib.util import find_spec

from examples.researchers import grounding, ranked_blocks
from examples.researchers.results.ranked_memory import summarize

HAS_ML = all(find_spec(name) for name in ("torch", "numpy", "sklearn", "scipy"))
if HAS_ML:
    from benchmark.autoresearch import engine
    from examples.researchers import agent_run
    from examples.researchers.results.ranked_memory import programs


class RankedBlockTests(unittest.TestCase):
    def test_catalog_matches_direct_options(self):
        tasks = summarize.read_tasks()
        self.assertEqual(set(ranked_blocks.BLOCKS), set(tasks))
        self.assertEqual(sum(map(len, ranked_blocks.BLOCKS.values())), 37)
        for task, blocks in ranked_blocks.BLOCKS.items():
            with self.subTest(task=task):
                direct = {
                    row["option"]
                    for row in tasks[task]
                    if row["option"].endswith(".direct")
                }
                self.assertEqual({block.card + ".direct" for block in blocks}, direct)
                for block in blocks:
                    self.assertIn(block.card, grounding.PAPERS)
                    self.assertTrue(block.description.strip())
                    tree = ast.parse(block.source)
                    self.assertIn(
                        "Correction",
                        [n.name for n in tree.body if isinstance(n, ast.ClassDef)],
                    )

    @unittest.skipUnless(HAS_ML, "Requires the CPU architecture environment")
    def test_composed_sources_and_untrained_probes(self):
        checked = 0
        for task_id in ranked_blocks.BLOCKS:
            task = engine.TASKS[task_id]
            for option, source in programs.options(task_id).items():
                with self.subTest(task=task_id, option=option):
                    checked += 1
                    if option != "backup":
                        agent_run.probe(task, source)
        self.assertEqual(checked, 108)
