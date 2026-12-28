import json
import os
import subprocess
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

# The distribution check also runs this suite outside the checkout against the wheel.
if find_spec("core") is None:
    from instinct_core import cli, graph, grow, harvest, search
else:
    from core import cli, graph, grow, harvest, search


class Retrieval(unittest.TestCase):
    def test_fixture_counts(self):
        for name, expected in zip(graph.EXAMPLES, ((4, 5, 5), (6, 6, 6))):
            g = graph.load(name)
            for mode, hits in zip(search.MODES, expected):
                with self.subTest(corpus=name, mode=mode):
                    result = grow.measure(g, graph.examples(name), mode)
                    self.assertEqual(result["complete"], hits)

    def test_returns_sources(self):
        idx = search.Index(graph.load("sequence"))
        top = idx.ask("Which learning rate should I use?", k=1)[0]
        self.assertEqual(top["playbook"]["id"], "lr")
        self.assertEqual(len(top["parents"]), 1)
        span = top["evidence"][0]["spans"][0]
        self.assertEqual(span["path"], "core/tutorial.py")
        self.assertEqual(idx.graph["commit"], span["sha256"])

    def test_no_signal(self):
        self.assertEqual(search.Index(graph.load("sequence")).ask("the what"), [])

    def test_lexical_and_local_vectors_need_no_cached_input(self):
        idx = search.Index(graph.load("sequence"))
        for mode in search.MODES:
            result = idx.ask("Find the learning rate ramp", mode=mode)
            self.assertEqual(result[0]["playbook"]["id"], "lr")
        self.assertEqual(idx.ask("the is", mode="hybrid"), [])

    def test_hierarchy_validation(self):
        g = graph.load("sequence")
        g["edges"][0]["target"] = "nonexistent"
        with self.assertRaises(ValueError):
            graph.validate(g)

    def test_incomplete_gold(self):
        with self.assertRaises(ValueError):
            grow.measure(
                graph.load("sequence"), [{"id": 1, "query": "Unknown", "required": []}]
            )


class Growth(unittest.TestCase):
    def setUp(self):
        self.g = graph.load("sequence")
        self.rows = graph.examples("sequence")
        self.discovery = [q for q in self.rows if q["split"] == "discovery"]

    def test_existing_control(self):
        after = grow.extend(self.g, cli.inference())
        self.assertIn(
            "sequence-5", grow.compare(self.g, after, self.rows, "lexical")["wins"]
        )
        self.assertIn("leakage", graph.indexes(after)[0]["mask"])
        self.assertNotIn("leakage", self.g["l1"])

    def test_mine_and_hold(self):
        clusters = grow.discover(self.g, self.discovery, "lexical")
        self.assertEqual((clusters[0]["anchor"], clusters[0]["demand"]), ("mask", 3))
        draft = grow.propose(
            self.g, self.discovery, "lexical", templates=[cli.inference()]
        )[0]
        report = grow.assess(self.g, self.rows, draft, "routed")
        self.assertEqual(report["decision"], "hold")
        self.assertFalse(report["checks"]["three_miss_groups_for_one_child"])
        self.assertEqual(report["evaluation"]["after"]["complete"], 4)
        self.assertEqual(report["cards"], 5)

    def test_no_split_leakage(self):
        with self.assertRaises(ValueError):
            grow.discover(self.g, self.rows)
        other = dict(self.rows[0], id="extra", split="evaluation")
        with self.assertRaisesRegex(ValueError, "both splits"):
            grow.check_queries(self.g, self.rows + [other], split=True)

    def test_missing_child_and_duplicate_id(self):
        for draft in (
            dict(cli.inference(), id="fit"),
            dict(cli.inference(), children=["missing"]),
        ):
            with self.assertRaises(ValueError):
                grow.extend(self.g, draft)

    def test_generic_draft(self):
        options = grow.propose(self.g, self.discovery, "lexical")
        self.assertEqual(options[0]["id"], "decision_mask")
        self.assertIn("window", options[0]["children"])

    def test_synthetic_positive_control(self):
        # Synthetic gate unit test. It is excluded from the reported benchmark.
        children = ["mask", "pad", "window"]
        rows = [
            {
                "id": str(i),
                "query": f"slate export {suffix}",
                "required": children,
                "split": "evaluation" if i == 3 else "discovery",
            }
            for i, suffix in enumerate(["alpha", "beta", "gamma", "delta"])
        ]
        draft = {
            "id": "slate",
            "question": "How do I export a slate?",
            "children": children,
        }
        result = grow.assess(self.g, rows, draft, "lexical")
        self.assertEqual(result["decision"], "promote")
        self.assertEqual(result["evaluation"]["wins"], ["3"])

    def test_reject_near_duplicate(self):
        draft = dict(cli.inference(), question=self.g["l1"]["fit"]["question"])
        report = grow.assess(self.g, self.rows, draft, "lexical")
        self.assertFalse(report["checks"]["distinct_parent"])


class StaticAnalysis(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.src = self.root / "network.py"
        self.src.write_text(
            "raise RuntimeError('must never import')\n"
            "def predict(n_heads=4):\n    return n_heads\n"
        )
        (self.root / "train.gin").write_text("Train.learning_rate = 0.00027182\n")

    def test_reference_not_runtime(self):
        g = harvest.harvest(self.root)
        self.assertEqual(graph.verify(g, self.root), 2)
        self.assertNotIn("0.00027182", json.dumps(g))
        self.assertEqual(
            graph.indexes(g)[0]["inspect_n_heads"], {"capacity", "attention"}
        )
        self.assertEqual(g["l2"]["inspect_predict"]["status"], "needs-review")

    def test_source_drift(self):
        g = harvest.harvest(self.root)
        self.src.write_text(self.src.read_text() + "# drift\n")
        with self.assertRaisesRegex(ValueError, "Source changed"):
            graph.verify(g, self.root)

    def test_tamper(self):
        g = harvest.harvest(self.root)
        span = next(iter(g["evidence"].values()))["spans"][0]
        span["span_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Stale citation"):
            graph.verify(g, self.root)
        span["path"] = "../outside"
        with self.assertRaisesRegex(ValueError, "outside"):
            graph.verify(g, self.root)

    def test_hidden_or_malformed_files(self):
        (self.root / "credentials.json").write_text('{"embedding_size": 16}')
        (self.root / "bad.py").write_text("def (")
        g = harvest.harvest(self.root)
        self.assertNotIn("credentials.json", g["source_sha256"])
        self.assertEqual(g["skipped"][0]["path"], "bad.py")

    def test_pinned_git_files(self):
        # Ignore the caller's signing, hook and repository settings.
        environment = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}

        def git(*args):
            subprocess.run(
                [
                    "git",
                    "-c",
                    "user.name=Test",
                    "-c",
                    "user.email=test@example.org",
                    "-c",
                    "commit.gpgsign=false",
                    "-c",
                    "core.hooksPath=.no-hooks",
                    *args,
                ],
                check=True,
                cwd=self.root,
                capture_output=True,
            )

        with patch.dict(os.environ, environment, clear=True):
            git("init", "-q")
            git("add", "network.py")
            git("commit", "-qm", "test")
            self.src.write_text("not valid Python!")
            g = harvest.harvest(self.root, "example/model")
        self.assertEqual(list(g["source_sha256"]), ["network.py"])
        self.assertIn("inspect_predict", g["l2"])
        url = next(iter(g["evidence"].values()))["spans"][0]["url"]
        self.assertIn("/blob/" + g["commit"] + "/network.py#L", url)

    def test_no_overwrite(self):
        with self.assertRaises(FileExistsError):
            graph.save(self.src, {})

    def test_cli_blocks_publication(self):
        draft = self.root / "proposal.json"
        output = self.root / "accepted.json"
        graph.save(draft, cli.inference())
        run = subprocess.run(
            [
                sys.executable,
                "-m",
                cli.__package__,
                "assess",
                "sequence",
                str(draft),
                "--mode",
                "routed",
                "-o",
                str(output),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(json.loads(run.stdout)["decision"], "hold")
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
