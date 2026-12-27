import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from modelgrove import ExperimentMemory, Sources, Trial
from modelgrove.graph import load, union_graph, verify
from modelgrove.search import Index


def example(**fields):
    return replace(
        Trial("a", "run", 1, "movies", "v1", "gr", 42, "starter", score=0.1), **fields
    )


class LedgerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = ExperimentMemory(self.root / "state.db")
        self.addCleanup(self.db.close)

    def test_immutable_idempotent_and_atomic(self):
        self.assertTrue(self.db.add(example()))
        self.assertFalse(self.db.add(example().record()))
        with self.assertRaisesRegex(ValueError, "immutable"):
            self.db.ingest([example(id="b", step=2), example(score=0.3)])
        self.assertEqual(self.db.snapshot(), 1)
        with self.assertRaises(ValueError):
            self.db.get("b")
        with ExperimentMemory(self.root / "state.db", create=False) as other:
            self.assertEqual(other.get("a"), example())

    def test_context_and_reference_integrity(self):
        self.db.add(example())
        for change in [
            {"seed": 43},
            {"dataset": "music"},
            {"conditions": {"epochs": 10}},
            {"exposure": ["x"]},
            {"split_id": "v2"},
            {"direction": "min"},
            {"metric": "loss"},
            {"model": "slm"},
            {"study": "aux"},
            {"ordered": False},
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.db.add(example(id="b", step=2, baseline="a", **change))
        with self.assertRaises(ValueError):
            self.db.add(example(id="c", run="other", baseline="a"))
        with self.assertRaises(ValueError):
            self.db.add(example(id="d", step=1))
        self.db.add(example(id="e", step=2, status="failed", score=None, reason="OOM"))
        for ref in ("e", "missing"):
            with self.assertRaises(ValueError):
                self.db.add(example(id="f", step=3, baseline=ref))

    def test_malformed_or_heldout(self):
        for change in [
            {"split": "test"},
            {"metrics": {"test_ndcg": 0.9}},
            {"conditions": {"nested": [{"held_out_score": 1}]}},
            {"metric": "holdout-auc"},
            {"curves": {"test_loss": [0.2]}},
            {"cost": {"cpu_seconds": -1}},
            {"score": float("nan")},
            {"cost": {"time": 1}},
            {"status": "late"},
            {"step": True},
            {"status": "failed", "score": None},
            {"curves": {"loss": []}},
            {"sources": [{}]},
            {"patterns": ["twice", "twice"]},
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.db.add(example(**change))
        self.assertEqual(self.db.snapshot(), 0)

    def test_tracking_and_failures(self):
        identity = {
            "run": "m",
            "dataset": "movies",
            "model": "slm",
            "split_id": "split",
            "seed": 7,
            "hypothesis": "projection",
        }
        with self.db.track(**identity, id="one", step=1) as event:
            event.log(loss=0.4)
            event.log(loss=0.2)
            event.cost["gpu_seconds"] = 15
            event.finish(0.35, recall=0.41)
        t = self.db.get("one")
        self.assertEqual(t.curves, {"loss": [0.4, 0.2]})
        self.assertEqual(t.metrics, {"recall": 0.41})
        self.assertEqual(set(t.cost), {"cpu_seconds", "wall_seconds", "gpu_seconds"})
        with (
            self.assertRaisesRegex(TimeoutError, "budget"),
            self.db.track(**identity, id="two", step=2, baseline="one") as event,
        ):
            event.log(loss=0.6)
            raise TimeoutError("budget")
        self.assertEqual(self.db.get("two").curves, {"loss": [0.6]})
        self.assertEqual(self.db.get("two").status, "timeout")
        with self.db.track(**identity, id="three", step=3) as event:
            event.reject("Exceeded cap", "late")
        with (
            self.assertRaisesRegex(ValueError, "finish"),
            self.db.track(**identity, id="four", step=4),
        ):
            pass
        with (
            self.assertRaisesRegex(ValueError, "Nonfinite"),
            self.db.track(**identity, id="five", step=5) as event,
        ):
            event.finish(float("nan"))
        self.assertEqual(self.db.stats()["outcomes"]["failure"], 4)
        self.assertEqual(self.db.trace("m")["best"], 0.35)
        self.assertEqual(
            self.db.trace("m")["cost"].keys(), {"cpu_seconds", "wall_seconds"}
        )

    def test_minimize_trace_and_snapshot(self):
        a = example(direction="min", metric="loss", score=5, cost={"cpu_seconds": 1})
        self.db.add(a)
        cutoff = self.db.snapshot()
        self.db.ingest(
            [
                replace(a, id="b", step=2, score=None, status="timeout", reason="bad"),
                replace(a, id="c", step=3, baseline="a", score=2),
                replace(a, id="d", step=4, baseline="c", score=2, cost={}),
            ]
        )
        trace = self.db.trace("run", target=2.5)
        self.assertEqual(trace["winner"], "c")
        self.assertEqual(
            trace["first_reached"], {"step": 3, "cost": {"cpu_seconds": 3}}
        )
        self.assertEqual(trace["aubc"], 3.5)
        self.assertEqual(trace["cost"], {})
        self.assertEqual(self.db.trace("run", as_of=cutoff)["best"], 5)
        self.assertEqual(self.db.stats(as_of=0)["trials"], 0)
        self.assertEqual(self.db.search(outcome="improved")[0]["mean_gain"], 3)
        self.assertEqual(self.db.stats(max_cpu=1)["trials"], 3)
        self.assertEqual(self.db.stats(outcome="tied")["trials"], 1)
        self.assertEqual(self.db.search("nonexistent"), [])
        with self.assertRaises(ValueError):
            self.db.stats(as_of=99)

    def test_sources_and_path_safety(self):
        path = self.root / "fit.py"
        path.write_text("a\nb\n")
        sources = Sources(self.root, "acme/recsys", "a" * 40)
        span = sources.cite("fit.py", 2, 2)
        self.db.ingest([example(sources=[span])], source=self.root)
        self.assertEqual(self.db.verify(self.root)["cited"], 1)
        self.assertTrue(self.db.show("a")["sources"][0]["url"].endswith("#L2-L2"))
        with self.assertRaises(ValueError):
            sources.verify(dict(span, span_sha256="0" * 64))
        for name in ("../escape", "/etc/test", "a/../../x", "foo\\bar", "."):
            with self.assertRaises(ValueError):
                sources.cite(name)
        path.write_text("changed\nb\n")
        with self.assertRaisesRegex(ValueError, "Stale"):
            self.db.verify(self.root)
        with self.assertRaises(ValueError):
            self.db.ingest([example(id="x", step=2, sources=[span])], source=self.root)
        self.assertEqual(self.db.snapshot(), 1)

    def test_export_includes_reference_chain_and_graph(self):
        self.db.seed("tutorial")
        scope = {
            "config": {"edit": "no_pop"},
            "dataset": "synthetic-head",
            "model": "dnn",
        }
        path = self.root / "out.jsonl.gz"
        info = self.db.export(path, **scope)
        self.assertEqual((info["selected"], info["exported"]), (3, 6))
        with ExperimentMemory() as other:
            other.import_file(path)
            self.assertEqual(self.db.compare(**scope), other.compare(**scope))
        with self.assertRaises(FileExistsError):
            self.db.export(path)
        report = self.db.graph(self.root / "graph.json", **scope)
        graph = load(report["graph"])
        self.assertEqual((report["l1"], report["l2"], report["evidence"]), (1, 1, 6))
        self.assertEqual(verify(graph, self.root), 1)
        self.assertIn(
            "regressed", Index(graph).ask("popularity")[0]["playbook"]["answer"]
        )
        with ExperimentMemory() as other:
            self.assertEqual(other.import_file(report["trials"])["inserted"], 6)
        Path(report["trials"]).write_text("changed")
        with self.assertRaises(ValueError):
            verify(graph, self.root)

    def test_cli_ask_and_stdin(self):
        def call(*args, data=None):
            cmd = [sys.executable, "-m", "modelgrove", *map(str, args)]
            return json.loads(
                subprocess.run(
                    cmd, input=data, text=True, check=True, capture_output=True
                ).stdout
            )

        path = self.root / "cli.db"
        row = example(hypothesis="AdamW learning rate", playbooks=["sequence/lr"])
        call("memory", "--db", path, "record", data=json.dumps(row.record()))
        basic = call("ask", "sequence", "learning rate", "-k", 1)
        both = call(
            "ask",
            "sequence",
            "learning rate",
            "-k",
            1,
            "--memory",
            path,
            "--dataset",
            "movies",
        )
        self.assertEqual(basic, both["implementation"])
        self.assertEqual(both["experiments"][0]["observations"][0]["id"], "a")
        self.assertEqual(
            call("memory", "--db", path, "stats", "--as-of", 0)["trials"], 0
        )


class SyntheticValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = ExperimentMemory()
        cls.db.seed()
        cls.addClassCleanup(cls.db.close)

    def test_corpus_counts_and_links(self):
        stats = self.db.stats()
        self.assertEqual(
            stats["outcomes"], {"unpaired": 12, "improved": 21, "regressed": 27}
        )
        self.assertEqual(stats["status"], {"completed": 60})
        root = Path(__file__).resolve().parents[1]
        self.assertEqual(self.db.verify(root)["cited"], 60)
        self.assertEqual(self.db.seed()["skipped"], 60)
        known = set(union_graph()["l2"])
        for r in self.db.records():
            self.assertTrue(set(r.playbooks) <= known)
            self.assertEqual(
                {s["kind"] for s in r.sources}, {"implementation", "measurement"}
            )
            self.assertEqual(r.split, "validation")

    def test_information_boundary_and_timing_units(self):
        self.assertEqual(
            self.db.stats(exclude_dataset="synthetic-head")["studies"], {"tutorial": 30}
        )
        self.assertEqual(self.db.stats(max_cpu=100)["trials"], 0)
        with self.assertRaisesRegex(ValueError, "no search order"):
            self.db.trace("tutorial/synthetic-tail/dnn/7")
        with self.assertRaisesRegex(ValueError, "tutorial"):
            self.db.seed("unavailable-study")

    def test_rerun_reproduces_every_row(self):
        from modelgrove.tutorial import trials

        for orig, stored in zip(trials(), self.db.records(), strict=True):
            self.assertEqual(orig, stored)

    def test_dataset_sign_reversal_and_no_cherry_picking(self):
        rows = self.db.compare(config={"edit": "no_pop"}, model="dnn")
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["outcomes"], {"improved": 3})
        self.assertEqual(rows[1]["outcomes"], {"regressed": 3})
        self.assertAlmostEqual(rows[0]["mean_gain"], 0.225719415)
        self.assertAlmostEqual(rows[1]["mean_gain"], -0.159301132)
        groups = self.db.search(
            "brand",
            config={"edit": "brand"},
            dataset="synthetic-tail",
            model="dnn",
            outcome="regressed",
        )
        self.assertEqual(groups[0]["outcomes"], {"improved": 1, "regressed": 2})
        self.assertIsNotNone(groups[0]["gain_sd"])

    def test_dependency_chain_roundtrip(self):
        with ExperimentMemory() as db, tempfile.TemporaryDirectory() as work:
            db.ingest(
                [
                    example(),
                    example(id="b", step=2, baseline="a"),
                    example(id="c", step=3, baseline="b", config={"depth": 4}),
                ]
            )
            path = Path(work) / "trials.jsonl"
            result = db.export(path, config={"depth": 4})
            self.assertEqual((result["selected"], result["exported"]), (1, 3))
            with ExperimentMemory() as replica:
                replica.import_file(path)
                self.assertEqual(list(db.records()), list(replica.records()))
