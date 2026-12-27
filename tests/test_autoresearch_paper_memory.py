"""Reproduce retrieval and paired claims without a model service or private pack."""

import json
import unittest
from collections import Counter
from copy import deepcopy
from importlib.util import find_spec

from benchmark.paper_memory import retrieval, submit

HAS_ML = all(find_spec(name) for name in ("torch", "sklearn", "numpy", "scipy"))
if HAS_ML:
    from benchmark.autoresearch import engine
    from benchmark.paper_memory import analysis, evaluate, experiment, report


class PaperMemory(unittest.TestCase):
    def test_cited_knowledge_graph(self):
        retrieval.check_graphs()
        graphs = retrieval.compile_graphs()
        self.assertEqual(len(graphs), 7)
        cards = [paper for g in graphs.values() for paper in g["evidence"].values()]
        self.assertEqual(len(cards), 32)
        self.assertEqual(len({p["url"] for p in cards}), 30)
        for card in cards:
            self.assertRegex(
                card["url"], r"^https://arxiv\.org/abs/[0-9]{4}\.[0-9]{4,5}v[0-9]+$"
            )
            self.assertTrue(card["claim"].strip() and card["limit"].strip())
        for g in graphs.values():
            for node in g["l2"].values():
                self.assertNotIn("plateau.", json.dumps(node))
                self.assertTrue(node["check"].strip())

    def test_no_impossible_or_repeat_proposals(self):
        rule = [{"shape": [3, 2], "used": ["00"], "tags": []}]
        batch = submit.parse("01 01 11 20 - why | check", rule)
        self.assertEqual(
            submit.parse("01 21 - why | check", rule, batch)[0]["codes"], ["21"]
        )
        for line in [
            "01 01 - why | check",
            "01 00 - why | check",
            "01 12 - why | check",
            "01 21 p1 why | check",
            "01 21 - why",
        ]:
            with self.assertRaises(ValueError):
                submit.parse(line, rule, batch)


@unittest.skipUnless(HAS_ML, "Requires the CPU architecture environment")
class PairedPaperStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = retrieval.ROOT / "results"
        cls.journal = list(evaluate.verified(cls.folder))

    def test_only_notes_differ_between_packets(self):
        for seed in retrieval.PLAN["order_seeds"]:
            left, a = experiment.packet(seed, "plain")
            right, b = experiment.packet(seed, "reflect")
            stripped = "\n".join(
                line
                for line in right.split("\n")
                if not line.startswith(("p1 ", "p2 "))
            )
            self.assertEqual(left, stripped)
            self.assertNotIn("arxiv", left.lower())
            self.assertNotIn("test_delta", right)
            self.assertEqual(a, [{**r, "tags": []} for r in b])
            self.assertEqual(Counter(len(r["tags"]) for r in b), {0: 1, 1: 3, 2: 26})
            for key in experiment.order(seed):
                packet = retrieval.review(engine.TASKS[key])
                self.assertIsNone(packet["progress"])
                for candidate in packet["candidates"]:
                    self.assertEqual(candidate["status"], "inspect")
                    self.assertFalse(candidate["prior"] or candidate["local"])
                    self.assertTrue(
                        candidate["id"].startswith(engine.TASKS[key].family + "/")
                    )

    def test_lock_attribution_and_refit_integrity(self):
        item, first, second = next(
            row for row in self.journal if row[0]["arm"] == "reflect"
        )
        self.assertNotEqual(first["pack"], second["pack"])
        run = item["run"]
        changed = deepcopy(item)
        changed["decisions"][0]["packet_id"] = "stale"
        with self.assertRaises(ValueError):
            evaluate.verify_lock(changed, run["task"], item["arm"], item["order_seed"])
        score = deepcopy(first)
        score["plateau"]["confirmed"] = not score["plateau"]["confirmed"]
        with self.assertRaises(ValueError):
            evaluate.verify_refit(run, score, first["pack"])
        with self.assertRaises(ValueError):
            evaluate.verify_refit(run, first, second["pack"])

    def test_confidence_resamples_whole_tasks(self):
        a = [("a", 1), ("b", -1), ("c", 0)]
        self.assertEqual(analysis.paired_interval(a), analysis.paired_interval(a * 3))
        self.assertEqual(analysis.paired_interval([("a", 1), ("a", -1)]), [0, 0])

    def test_replay_every_session_and_summary(self):
        self.assertEqual(len(self.journal), 180)
        rows = analysis.pairs(self.journal)
        self.assertEqual(len(rows), 90)
        self.assertEqual(set(Counter(r["task"] for r in rows).values()), {3})
        expected = json.loads((self.folder / "summary.json").read_text())
        self.assertEqual(analysis.summarize(rows), expected)
        self.assertEqual(
            (retrieval.ROOT / "RESULTS.md").read_text(),
            report.scorecard(rows, expected),
        )
        self.assertEqual((retrieval.ROOT / "PAPERS.md").read_text(), report.index())
        for p in evaluate.PACKS:
            plain = sum(r["plain"][p]["plateau"]["confirmed"] for r in rows)
            treatment = sum(r["reflect"][p]["plateau"]["confirmed"] for r in rows)
            self.assertAlmostEqual(expected[p]["delta"], (treatment - plain) / 90)
            self.assertEqual(
                expected[p]["reflect_only"] - expected[p]["plain_only"],
                treatment - plain,
            )
