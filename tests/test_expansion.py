"""Regression coverage for pinned evidence, paired controls and cross-repo retrieval."""
import csv
import subprocess
import sys
import unittest
from pathlib import Path

from modelgrove.graph import ADDITIONS, EXAMPLES, examples, indexes, load, union_graph
from modelgrove.impact import MatchedIndex, credit, evaluate, paired
from modelgrove.search import Index


class Expansion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = evaluate()
        cls.tables = cls.report["summary"]

    def test_expanded_counts(self):
        g = union_graph()
        self.assertEqual([len(g[t]) for t in ("l1", "l2", "evidence")], [40, 119, 140])
        self.assertEqual(sum(len(examples(k)) for k in EXAMPLES), 181)
        self.assertEqual(len(self.report["queries"]), 181)

    def test_evidence_candidates(self):
        for name in ADDITIONS:
            with self.subTest(name=name):
                g = load(name)
                _, refs = indexes(g)
                self.assertEqual(len(refs), 14)
                self.assertEqual(set(refs), {t for q in examples(name) for t in q["required"]})
                for ids in refs.values():
                    card, = ids
                    span, = g["evidence"][card]["spans"]
                    self.assertIn(span["path"], g["source_sha256"])
                    self.assertIn(f"{g['repo']}/blob/{g['commit']}/", span["url"])

    def test_pooled_provenance(self):
        graph = union_graph()
        self.assertEqual(graph["l2"]["rqvae/padding"]["repository"], "EdoardoBotta/RQ-VAE-Recommender")
        self.assertNotEqual(graph["evidence"]["rqvae/E01"]["revision"],
                            graph["evidence"]["colbert/E01"]["revision"])
        _, refs = indexes(graph)
        self.assertTrue(all(k.startswith("colbert/") for k in refs["colbert/padding"]))
        answer = Index(graph).ask("How to recall all top_k docs?", "hybrid", k=1)[0]
        self.assertEqual(answer["playbook"]["id"], "colbert/budget")
        with self.assertRaises(ValueError):
            union_graph(("onerec", "onerec"))

    def test_frozen_scores(self):
        for name, counts in {"new": (66, 79, 80, 80, 83), "issues": (27, 26, 26, 26, 31),
                             "probes": (39, 53, 54, 54, 52)}.items():
            self.assertEqual(tuple(self.tables[name][m]["complete"] for m in
                                   ("code", "flat", "hybrid", "routed", "combined")), counts)
        self.assertEqual(self.tables["original"]["hybrid"]["complete"], 52)
        self.assertEqual(self.tables["original"]["pool3"]["complete"], 38)
        self.assertEqual(self.tables["original"]["pool8"]["complete"], 30)

    def test_code_and_playbook_scoring_use_same_candidates(self):
        for name in ADDITIONS:
            idx = MatchedIndex(name)
            q = examples(name)[0]["query"]
            a, b, both = [idx.score(q, mode) for mode in ("code", "hybrid", "combined")]
            self.assertEqual(a.keys(), b.keys())
            for key in idx.graph["l2"]:
                self.assertEqual(both[key], (a[key] + b[key]) / 2)
        with self.assertRaises(ValueError):
            MatchedIndex("hstu")

    def test_paired_counts(self):
        new = self.report["comparisons"]["new_combined"]
        self.assertEqual([len(new["wins"]), len(new["losses"])], [20, 3])
        self.assertEqual(new["delta_pp"], 17)
        self.assertEqual(credit({"a", "b"}, ["x", "b", "c", "a"]),
                         dict(complete=0, recall=0.5, top1=0, rr=0.5))
        self.assertAlmostEqual(self.report["comparisons"]["issues_combined"]["exact_p"], 0.2890625)

    def test_issue_context_subset(self):
        path = Path(__file__).resolve().parents[1] / "results" / "issue-context.csv"
        with path.open(encoding="utf-8") as fp:
            rows = list(csv.DictReader(fp))
        original = {(k, q["id"]): q["required"] for k in ADDITIONS
                    for q in examples(k) if q["kind"] == "issue"}
        self.assertEqual(len(rows), 40)
        self.assertEqual({(q["corpus"], q["issue"]): q["required"].split() for q in rows}, original)
        data = [dict(id=r["issue"], corpus=r["corpus"], required=r["required"].split(),
                     ranked={m: r[m].split() for m in ("code", "combined")}) for r in rows]
        delta = paired(data, right="combined")
        self.assertEqual([len(delta["wins"]), len(delta["losses"])], [6, 0])

    def test_documented_commands_offline(self):
        for args in [["impact"], ["ask", "colbert", "How to recall all top_k docs?", "--mode", "combined"]]:
            result = subprocess.run([sys.executable, "-m", "modelgrove", *args], capture_output=True,
                                    check=True, text=True)
            self.assertTrue(result.stdout.strip())
