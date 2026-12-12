import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from modelgrove.cli import inference
from modelgrove.graph import ORIGINAL, examples, indexes, load, save, validate, verify
from modelgrove.grow import assess, check_queries, compare, discover, extend, measure, propose
from modelgrove.harvest import harvest
from modelgrove.search import Index, MODES


class Retrieval(unittest.TestCase):
    def test_fixture_counts(self):
        for name, expected in zip(ORIGINAL, ((19, 20, 20), (12, 15, 15), (15, 17, 17))):
            g = load(name)
            for mode, hits in zip(MODES, expected):
                with self.subTest(corpus=name, mode=mode):
                    result = measure(g, examples(name), mode)
                    self.assertEqual(result["complete"], hits)

    def test_returns_sources(self):
        idx = Index(load("recbole"))
        top = idx.ask("Which optimizer and learning rate control training?", k=1)[0]
        self.assertEqual(top["playbook"]["id"], "optim")
        self.assertEqual(len(top["parents"]), 2)
        self.assertIn(idx.graph["commit"], top["evidence"][0]["spans"][0]["url"])

    def test_no_signal(self):
        self.assertEqual(Index(load("hstu")).ask("the what"), [])

    def test_cache_miss_is_explicit(self):
        with self.assertRaisesRegex(ValueError, "Uncached"):
            Index(load("sasrec")).ask("A previously unseen query", mode="hybrid")

    def test_hierarchy_validation(self):
        g = load("recbole")
        g["edges"][0]["target"] = "nonexistent"
        with self.assertRaises(ValueError):
            validate(g)

    def test_incomplete_gold(self):
        with self.assertRaises(ValueError):
            measure(load("hstu"), [{"id": 1, "query": "Unknown", "required": []}])


class Growth(unittest.TestCase):
    def setUp(self):
        self.g = load("recbole")
        self.rows = examples("recbole")
        self.discovery = [q for q in self.rows if q["split"] == "discovery"]

    def test_existing_control(self):
        after = extend(self.g, inference())
        self.assertEqual(compare(self.g, after, self.rows, "lexical")["wins"], ["632"])
        self.assertEqual(compare(self.g, after, self.rows, "hybrid")["wins"], [])
        self.assertIn("inference", indexes(after)[0]["predict"])
        self.assertNotIn("inference", self.g["l1"])

    def test_mine_and_hold(self):
        clusters = discover(self.g, self.discovery, "routed")
        self.assertEqual((clusters[0]["anchor"], clusters[0]["demand"]), ("predict", 4))
        draft = propose(self.g, self.discovery, "routed", templates=[inference()])[0]
        report = assess(self.g, self.rows, draft)
        self.assertEqual(report["decision"], "hold")
        self.assertEqual(report["evaluation"]["after"]["complete"], 7)
        self.assertEqual(report["cards"], 8)

    def test_no_split_leakage(self):
        with self.assertRaises(ValueError):
            discover(self.g, self.rows)
        other = dict(self.rows[0], id="extra", split="evaluation", query="different text")
        with self.assertRaisesRegex(ValueError, "both splits"):
            check_queries(self.g, self.rows + [other], split=True)

    def test_missing_child_and_duplicate_id(self):
        for draft in (dict(inference(), id="fit"), dict(inference(), children=["missing"])):
            with self.assertRaises(ValueError):
                extend(self.g, draft)

    def test_generic_draft(self):
        options = propose(self.g, self.discovery, "hybrid")
        self.assertEqual(options[0]["id"], "decision_predict")
        self.assertIn("checkpoint", options[0]["children"])

    def test_synthetic_positive_control(self):
        # Synthetic gate unit test. It is excluded from the reported benchmark.
        children = ["checkpoint", "full", "gather"]
        rows = [dict(id=str(i), query=f"slate export {suffix}", required=children,
                     split="evaluation" if i == 3 else "discovery")
                for i, suffix in enumerate(["alpha", "beta", "gamma", "delta"])]
        draft = dict(id="slate", question="How do I export a slate?", children=children)
        result = assess(self.g, rows, draft, "lexical")
        self.assertEqual(result["decision"], "promote")
        self.assertEqual(result["evaluation"]["wins"], ["3"])

    def test_reject_near_duplicate(self):
        draft = dict(inference(), question=self.g["l1"]["fit"]["question"])
        self.assertFalse(assess(self.g, self.rows, draft, "lexical")["checks"]["distinct_parent"])


class StaticAnalysis(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.src = self.root / "network.py"
        self.src.write_text("raise RuntimeError('must never import')\n"
                            "def predict(n_heads=4):\n    return n_heads\n")
        (self.root / "train.gin").write_text("Train.learning_rate = 0.00027182\n")

    def test_reference_not_runtime(self):
        g = harvest(self.root)
        self.assertEqual(verify(g, self.root), 2)
        self.assertNotIn("0.00027182", json.dumps(g))
        self.assertEqual(indexes(g)[0]["inspect_n_heads"], {"capacity", "attention"})
        self.assertEqual(g["l2"]["inspect_predict"]["status"], "needs-review")

    def test_source_drift(self):
        g = harvest(self.root)
        self.src.write_text(self.src.read_text() + "# drift\n")
        with self.assertRaisesRegex(ValueError, "Source changed"):
            verify(g, self.root)

    def test_tamper(self):
        g = harvest(self.root)
        span = next(iter(g["evidence"].values()))["spans"][0]
        span["span_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Stale citation"):
            verify(g, self.root)
        span["path"] = "../outside"
        with self.assertRaisesRegex(ValueError, "outside"):
            verify(g, self.root)

    def test_hidden_or_malformed_files(self):
        (self.root / "credentials.json").write_text('{"embedding_size": 16}')
        (self.root / "bad.py").write_text("def (")
        g = harvest(self.root)
        self.assertNotIn("credentials.json", g["source_sha256"])
        self.assertEqual(g["skipped"][0]["path"], "bad.py")

    def test_pinned_git_files(self):
        def git(*args):
            subprocess.run(["git", *args], check=True, cwd=self.root, capture_output=True)
        git("init", "-q")
        git("add", "network.py")
        git("-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "test")
        self.src.write_text("not valid Python!")
        g = harvest(self.root, "example/model")
        self.assertEqual(list(g["source_sha256"]), ["network.py"])
        self.assertIn("inspect_predict", g["l2"])
        url = next(iter(g["evidence"].values()))["spans"][0]["url"]
        self.assertIn("/blob/" + g["commit"] + "/network.py#L", url)

    def test_no_overwrite(self):
        with self.assertRaises(FileExistsError):
            save(self.src, {})

    def test_cli_blocks_publication(self):
        draft = self.root / "proposal.json"
        output = self.root / "accepted.json"
        save(draft, inference())
        run = subprocess.run([sys.executable, "-m", "modelgrove", "assess", "recbole",
                              str(draft), "--mode", "routed", "-o", str(output)],
                             capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(run.stdout)["decision"], "hold")
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
