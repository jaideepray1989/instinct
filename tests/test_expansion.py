"""Matched retrieval checks across two independent tutorial scopes."""

import json
import subprocess
import sys
import unittest

from modelgrove.graph import EXAMPLES, examples, indexes, load, union_graph
from modelgrove.impact import MatchedIndex, credit, evaluate, paired
from modelgrove.search import Index, Vectors


class Expansion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = evaluate()
        cls.tables = cls.report["summary"]

    def test_expanded_counts(self):
        g = union_graph()
        self.assertEqual([len(g[t]) for t in ("l1", "l2", "evidence")], [5, 10, 12])
        self.assertEqual(sum(len(examples(k)) for k in EXAMPLES), 14)
        self.assertEqual(len(self.report["queries"]), 14)

    def test_evidence_candidates(self):
        for name in EXAMPLES:
            with self.subTest(name=name):
                g = load(name)
                _, refs = indexes(g)
                self.assertEqual(len(refs), 5)
                self.assertEqual(
                    set(refs), {t for q in examples(name) for t in q["required"]}
                )
                for ids in refs.values():
                    for card in ids:
                        (span,) = g["evidence"][card]["spans"]
                        self.assertIn(span["path"], g["source_sha256"])
                        self.assertEqual(span["sha256"], g["commit"])

    def test_pooled_provenance(self):
        graph = union_graph()
        _, refs = indexes(graph)
        for key, cards in refs.items():
            self.assertTrue(all(k.startswith(key.split("/")[0] + "/") for k in cards))
            self.assertEqual(graph["l2"][key]["repository"], "Instinct tutorial")
        answer = Index(graph).ask("How can I use the neighbor graph?", "hybrid", k=1)[0]
        self.assertEqual(answer["playbook"]["id"], "ranking/graph")
        with self.assertRaises(ValueError):
            union_graph(("ranking", "ranking"))

    def test_scoped_and_pooled_scores(self):
        for name, counts in {
            "all": (11, 11, 11, 11, 11),
            "sequence": (5, 5, 5, 5, 5),
            "ranking": (6, 6, 6, 6, 6),
        }.items():
            self.assertEqual(
                tuple(
                    self.tables[name][m]["complete"]
                    for m in ("code", "flat", "hybrid", "routed", "combined")
                ),
                counts,
            )
        self.assertEqual(self.tables["all"]["lexical"]["complete"], 10)
        self.assertEqual(self.tables["all"]["pooled"]["n"], 14)

    def test_code_and_playbook_scoring_use_same_candidates(self):
        for name in EXAMPLES:
            idx = MatchedIndex(name)
            q = examples(name)[0]["query"]
            a, b, both = [idx.score(q, mode) for mode in ("code", "hybrid", "combined")]
            self.assertEqual(a.keys(), b.keys())
            for key in idx.graph["l2"]:
                self.assertEqual(both[key], (a[key] + b[key]) / 2)
        with self.assertRaises(ValueError):
            MatchedIndex("unknown")

    def test_paired_counts(self):
        rows = [
            {
                "corpus": "x",
                "id": str(i),
                "required": ["a"],
                "ranked": {"code": [], "hybrid": ["a"]},
            }
            for i in range(5)
        ]
        result = paired(rows)
        self.assertEqual([len(result["wins"]), len(result["losses"])], [5, 0])
        self.assertEqual(result["delta_pp"], 100)
        self.assertAlmostEqual(result["exact_p"], 0.0625)
        self.assertEqual(
            credit({"a", "b"}, ["x", "b", "c", "a"]),
            {"complete": 0, "recall": 0.5, "top1": 0, "rr": 0.5},
        )

    def test_explicit_encoder_replaces_offline_features_for_all_inputs(self):
        from unittest.mock import Mock

        vectors = Vectors("local")
        vectors.encode = Mock(side_effect=lambda texts: {t: [1.0, 0.0] for t in texts})
        idx = MatchedIndex("sequence", vectors)
        for m in ("code", "combined", "flat", "routed"):
            self.assertEqual(set(idx.score("foo", m)), set(idx.docs))
        self.assertTrue(set(idx.code.values()) <= vectors.extra.keys())
        self.assertTrue(set(idx.docs.values()) <= vectors.extra.keys())
        self.assertTrue(all(v == [1.0, 0.0] for v in vectors.extra.values()))

    def test_documented_commands_offline(self):
        for args in [
            ["impact", "--json"],
            ["ask", "sequence", "learning rate", "--mode", "combined"],
        ]:
            result = subprocess.run(
                [sys.executable, "-m", "modelgrove", *args],
                capture_output=True,
                check=True,
                text=True,
            )
            self.assertTrue(json.loads(result.stdout))
