import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from benchmark.memory.audit import ROOT, replay
from modelgrove import ExperimentMemory, Sources, Trial
from modelgrove.graph import load, union_graph, verify
from modelgrove.search import Index


def example(**fields):
    return replace(Trial("a", "run", 1, "movies", "v1", "gr", 42, "starter", score=.1), **fields)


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
            self.db.ingest([example(id="b", step=2), example(score=.3)])
        self.assertEqual(self.db.snapshot(), 1)
        with self.assertRaises(ValueError):
            self.db.get("b")
        with ExperimentMemory(self.root / "state.db", create=False) as other:
            self.assertEqual(other.get("a"), example())

    def test_context_and_reference_integrity(self):
        self.db.add(example())
        for change in [dict(seed=43), dict(dataset="music"), dict(conditions={"epochs": 10}),
                       dict(exposure=["x"]), dict(split_id="v2"), dict(direction="min"),
                       dict(metric="loss"), dict(model="slm"), dict(study="aux"), dict(ordered=False)]:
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
        for change in [dict(split="test"), dict(metrics={"test_ndcg": .9}),
                       dict(conditions={"nested": [{"held_out_score": 1}]}),
                       dict(metric="holdout-auc"), dict(curves={"test_loss": [.2]}),
                       dict(cost={"cpu_seconds": -1}), dict(score=float("nan")),
                       dict(cost={"time": 1}), dict(status="late"), dict(step=True),
                       dict(status="failed", score=None), dict(curves={"loss": []}),
                       dict(sources=[{}]), dict(patterns=["twice", "twice"])]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.db.add(example(**change))
        self.assertEqual(self.db.snapshot(), 0)

    def test_tracking_and_failures(self):
        identity = dict(run="m", dataset="movies", model="slm", split_id="split", seed=7,
                        hypothesis="projection")
        with self.db.track(**identity, id="one", step=1) as event:
            event.log(loss=.4)
            event.log(loss=.2)
            event.cost["gpu_seconds"] = 15
            event.finish(.35, recall=.41)
        t = self.db.get("one")
        self.assertEqual(t.curves, {"loss": [.4, .2]})
        self.assertEqual(t.metrics, {"recall": .41})
        self.assertEqual(set(t.cost), {"cpu_seconds", "wall_seconds", "gpu_seconds"})
        with self.assertRaisesRegex(TimeoutError, "budget"):
            with self.db.track(**identity, id="two", step=2, baseline="one") as event:
                event.log(loss=.6)
                raise TimeoutError("budget")
        self.assertEqual(self.db.get("two").curves, {"loss": [.6]})
        self.assertEqual(self.db.get("two").status, "timeout")
        with self.db.track(**identity, id="three", step=3) as event:
            event.reject("Exceeded cap", "late")
        with self.assertRaisesRegex(ValueError, "finish"):
            with self.db.track(**identity, id="four", step=4):
                pass
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            with self.db.track(**identity, id="five", step=5) as event:
                event.finish(float("nan"))
        self.assertEqual(self.db.stats()["outcomes"]["failure"], 4)
        self.assertEqual(self.db.trace("m")["best"], .35)
        self.assertEqual(self.db.trace("m")["cost"].keys(), {"cpu_seconds", "wall_seconds"})

    def test_minimize_trace_and_snapshot(self):
        a = example(direction="min", metric="loss", score=5, cost={"cpu_seconds": 1})
        self.db.add(a)
        cutoff = self.db.snapshot()
        self.db.ingest([replace(a, id="b", step=2, score=None, status="timeout", reason="bad"),
                        replace(a, id="c", step=3, baseline="a", score=2),
                        replace(a, id="d", step=4, baseline="c", score=2, cost={})])
        trace = self.db.trace("run", target=2.5)
        self.assertEqual(trace["winner"], "c")
        self.assertEqual(trace["first_reached"], {"step": 3, "cost": {"cpu_seconds": 3}})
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
        sources = Sources(self.root, "acme/recsys", "a"*40)
        span = sources.cite("fit.py", 2, 2)
        self.db.ingest([example(sources=[span])], source=self.root)
        self.assertEqual(self.db.verify(self.root)["cited"], 1)
        self.assertTrue(self.db.show("a")["sources"][0]["url"].endswith("#L2-L2"))
        with self.assertRaises(ValueError):
            sources.verify(dict(span, span_sha256="0"*64))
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
        self.db.seed("pilot")
        scope = dict(config={"edit": "pop"}, dataset="patio", model="dnn")
        path = self.root / "out.jsonl.gz"
        info = self.db.export(path, **scope)
        self.assertEqual((info["selected"], info["exported"]), (3, 9))
        with ExperimentMemory() as other:
            other.import_file(path)
            self.assertEqual(self.db.compare(**scope), other.compare(**scope))
        with self.assertRaises(FileExistsError):
            self.db.export(path)
        report = self.db.graph(self.root / "graph.json", **scope)
        graph = load(report["graph"])
        self.assertEqual((report["l1"], report["l2"], report["evidence"]), (1, 1, 6))
        self.assertEqual(verify(graph, self.root), 1)
        self.assertIn("regressed", Index(graph).ask("popularity")[0]["playbook"]["answer"])
        with ExperimentMemory() as other:
            self.assertEqual(other.import_file(report["trials"])["inserted"], 9)
        Path(report["trials"]).write_text("changed")
        with self.assertRaises(ValueError):
            verify(graph, self.root)

    def test_cli_ask_and_stdin(self):
        def call(*args, data=None):
            cmd = [sys.executable, "-m", "modelgrove", *map(str, args)]
            return json.loads(subprocess.run(cmd, input=data, text=True, check=True, capture_output=True).stdout)
        path = self.root / "cli.db"
        row = example(hypothesis="AdamW learning rate", playbooks=["sasrec/lr"])
        call("memory", "--db", path, "record", data=json.dumps(row.record()))
        basic = call("ask", "sasrec", "learning rate", "-k", 1)
        both = call("ask", "sasrec", "learning rate", "-k", 1, "--memory", path, "--dataset", "movies")
        self.assertEqual(basic, both["implementation"])
        self.assertEqual(both["experiments"][0]["observations"][0]["id"], "a")
        self.assertEqual(call("memory", "--db", path, "stats", "--as-of", 0)["trials"], 0)


class FrozenValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = ExperimentMemory()
        cls.db.seed()
        cls.addClassCleanup(cls.db.close)

    def test_corpus_counts_and_links(self):
        audit = json.loads((ROOT / "benchmark/memory/audit.json").read_text())
        stats = self.db.stats()
        self.assertEqual(stats["outcomes"], {"unpaired": 225, "improved": 3935, "regressed": 432, "failure": 34})
        self.assertEqual(stats["status"], {"completed": 4592, "timeout": 27, "late": 7})
        self.assertEqual(self.db.verify(ROOT), audit["source_check"])
        self.assertEqual(self.db.seed("pilot")["skipped"], 162)
        known = set(union_graph()["l2"])
        for r in self.db.records():
            self.assertTrue(set(r.playbooks) <= known)
            self.assertEqual({s["kind"] for s in r.sources}, {"implementation", "measurement"})
            if r.status != "completed":
                self.assertIsNone(r.score)
                self.assertFalse(r.metrics)

    def test_information_boundary_and_timing_units(self):
        self.assertEqual(self.db.stats(exclude_dataset="ml100k")["studies"], {"pilot": 162, "grid": 576})
        self.assertEqual(self.db.stats(study="native", exclude_dataset="patio")["trials"], 2700)
        self.assertEqual(self.db.stats(study="grid", max_cpu=100)["trials"], 0)
        trial = self.db.get("grid/209/instruments/dnn/0")
        self.assertEqual(trial.curves["val"][-1], trial.score)
        self.assertEqual(len(trial.curves["train_loss"]), 5)
        with self.assertRaisesRegex(ValueError, "no search order"):
            self.db.trace(trial.run)

    def test_source_logs_rebuild_the_packaged_trials(self):
        from scripts.build_memory import records
        for name in ("pilot", "grid", "native"):
            for orig, stored in zip(records(name), self.db.records(study=name), strict=True):
                self.assertEqual(orig, stored)

    def test_dataset_sign_reversal_and_no_cherry_picking(self):
        rows = self.db.compare(study="pilot", config={"edit": "pop"}, model="dnn")
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["outcomes"], {"improved": 3})
        self.assertEqual(rows[1]["outcomes"], {"regressed": 3})
        self.assertAlmostEqual(rows[0]["mean_gain"], .00241264193)
        self.assertAlmostEqual(rows[1]["mean_gain"], -.00495815493)
        groups = self.db.search("popularity", study="pilot", config={"edit": "pop"},
                                dataset="ml1m", model="gr", outcome="regressed")
        self.assertEqual(groups[0]["outcomes"], {"improved": 2, "regressed": 1})
        self.assertIsNotNone(groups[0]["gain_sd"])

    def test_archived_search_curves(self):
        result = replay(self.db)
        self.assertEqual(result["means_checked"], 160)
        self.assertLess(max(result["max_abs_error"].values()), 1e-10)
