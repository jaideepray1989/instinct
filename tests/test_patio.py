"""Offline checks for provenance, separation of evaluation data and usable retrieval."""
import json
from pathlib import Path
import unittest

from modelgrove import ExperimentMemory
from modelgrove.graph import CATALOG, digest, examples, indexes, load, union_graph, verify
from modelgrove.grow import measure
from modelgrove.search import Index
from scripts.build_patio import build_graph, papers, trials

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "benchmark/patio"


class Patio(unittest.TestCase):
    def test_paper_code_and_local_evidence(self):
        g = load("patio")
        self.assertEqual(g, build_graph())
        for card in g["evidence"].values():
            if card["kind"] == "local":
                for span in card["spans"]:
                    self.assertTrue(span["url"].startswith("https://github.com/jaideepray1989/instinct/blob/"))
        self.assertEqual(verify(g, ROOT), 3)
        self.assertEqual(len({p["repo"] for p in papers()}), 6)
        self.assertEqual(len({p["url"] for p in papers()}), 6)
        _, refs = indexes(g)
        self.assertEqual(len(refs), 12)
        for ids in refs.values():
            self.assertEqual({g["evidence"][i]["kind"] for i in ids}, {"paper", "code", "local"})
        cited = [s for c in g["evidence"].values() for s in c.get("upstream", [])]
        self.assertEqual(len(cited), 14)
        for span in cited:
            self.assertIn(f"/blob/{span['revision']}/{span['path']}#L", span["url"])
        self.assertNotIn("confirmation.json", json.dumps(g))

    def test_packaged_memory_is_only_validation(self):
        with ExperimentMemory() as db:
            self.assertEqual(db.seed("patio", source=ROOT)["inserted"], 108)
            self.assertEqual(list(db.records()), list(trials()))
            self.assertEqual(db.stats(exclude_dataset="patio")["trials"], 0)
            self.assertEqual(len(db.compare()), 36)
            self.assertEqual({t.seed for t in db.records()}, {4217, 6761, 8243})
            self.assertEqual({t.playbooks[0] for t in db.records()}, {"patio/"+k for k in load("patio")["l2"]})
            for t in db.records():
                self.assertTrue(all("confirmation" not in s["path"] for s in t.sources))
                self.assertEqual(t.split, "validation")
            rows = db.compare(config={"edit": "description"})
            self.assertEqual(len(rows), 3)
            self.assertTrue(all(row["mean_gain"] > 0 for row in rows))
            self.assertEqual(db.stats()["outcomes"], {"unpaired": 9, "improved": 41, "regressed": 58})

    def test_offline_queries(self):
        q = examples("patio")
        self.assertEqual(len(q), 20)
        for mode in ("lexical", "hybrid", "routed"):
            result = measure(load("patio"), q, mode)
            self.assertGreaterEqual(result["complete"], 19)
        search = Index(union_graph(CATALOG))
        self.assertEqual(search.rank(q[4]["query"], "hybrid")[0][0], "patio/description")

    def test_shuffle_preserves_coverage_and_reproduces_screen(self):
        data = json.loads((STUDY/"results/shuffle.json").read_text())
        sel = json.loads((STUDY/"results/selection.json").read_text())
        self.assertEqual(data["split"], "validation")
        self.assertEqual(len(data["shuffled"]), 99)
        self.assertEqual(data["available"], sel["profile"]["description"])
        self.assertAlmostEqual(data["actual"], sel["scores"]["description"]["ndcg"])
        self.assertEqual(sum(v >= data["actual"] for v in data["shuffled"]), data["at_least_actual"])

    def test_selection_and_confirmation_match(self):
        lock = STUDY/"results/selection.json"
        selected = json.loads(lock.read_text())
        for path, hashed in selected["sources"].items():
            self.assertEqual(digest((STUDY/path).read_bytes()), hashed)
        self.assertEqual(selected["selection"], max(selected["scores"], key=lambda k: selected["scores"][k]["ndcg"]))
        final = json.loads((STUDY/"results/confirmation.json").read_text())
        self.assertEqual(digest(lock.read_bytes()), final["selection_sha256"])
        self.assertEqual(set(final["scores"]), {"mixed", selected["selection"]})
        self.assertTrue(set(final["seeds"]).isdisjoint({4217, 6761, 8243}))
        self.assertEqual(final["users"], 1409)
        for i, delta in enumerate(final["mean_delta"]):
            self.assertAlmostEqual(delta, final["scores"]["description"]["mean"][i] -
                                   final["scores"]["mixed"]["mean"][i])
