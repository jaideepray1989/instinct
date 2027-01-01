"""Integration checks for the architecture research protocol, including unpublished test draws."""

import json
import re
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

HAS_ML = all(find_spec(package) for package in ("torch", "numpy", "sklearn", "scipy"))
if HAS_ML:
    import torch
    from benchmark.autoresearch import engine, study, judge, report, participant


@unittest.skipUnless(HAS_ML, "Requires the optional PyTorch environment")
class AutoResearch(unittest.TestCase):
    def test_budget_lock_and_attempt_snapshot(self):
        task = engine.TASKS["search.dnn.ad-fields"]
        session = study.new_session(task)
        config = {"features": "log", "width": "16"}
        row = study.attempt(
            session, {"config": config}, "Reduce the influence of raw scale."
        )
        self.assertIn("validation", row)
        config["width"] = "8"
        self.assertEqual(row["candidate"]["config"]["width"], "16")
        self.assertIn(
            "error", study.attempt(session, row["candidate"], "Repeated settings")
        )
        for _ in range(engine.BUDGET - 3):
            self.assertIn(
                "error", study.attempt(session, {"config": {"x": "z"}}, "Invalid axis")
            )
        with self.assertRaises(ValueError):
            study.attempt(session, {"config": config}, "Over budget")
        with self.assertRaises(ValueError):
            study.lock(session, 3)
        study.lock(session, 2)
        self.assertEqual(session["lock"]["invalid"], 6)
        self.assertEqual(task, study.check_lock(session))
        with self.assertRaises(ValueError):
            study.attempt(session, {"config": config}, "After lock")
        session["trials"][1]["candidate"]["config"]["width"] = "12"
        with self.assertRaises(ValueError):
            judge.score(session)

    def test_quality_direction_and_size_gate(self):
        def row(value, size):
            return {"score": value, "parameters": size, "buffers": 0}

        for task, baseline, ok, bad in (
            ("search.tabular.cultivar", 0.8, 0.78, 0.779),
            ("transfer.vision.grain", 0.4, 0.42, 0.421),
        ):
            t = engine.TASKS[task]
            self.assertEqual(t.track, "perf")
            self.assertEqual(
                engine.compare(t, row(baseline, 10), row(ok, 4))["gain"], 0.6
            )
            self.assertIsNone(engine.compare(t, row(baseline, 10), row(bad, 4))["gain"])
        t = engine.TASKS["search.dnn.ad-fields"]
        self.assertAlmostEqual(
            engine.compare(t, row(0.4, 10), row(0.5, 5))["gain"], -0.1
        )
        with self.assertRaises(ValueError):
            engine.metric(t, torch.tensor([[float("nan"), 0.5]]), torch.tensor([1]))

    def test_ndcg_cutoff_and_ties(self):
        t = engine.TASKS["search.gr.session-turn"]
        scores = torch.zeros(3, 64)
        result = engine.metric(t, scores, torch.tensor([0, 2, 10]))
        self.assertAlmostEqual(result, (1 + 0.5 + 0) / 3)

    def test_private_pack_and_early_stop(self):
        task = engine.TASKS["transfer.gr.cross-store"]
        with self.assertRaises(ValueError):
            engine.public_data(task.id, "test")
        run = study.new_session(task)
        with self.assertRaises(ValueError):
            judge.score(run)
        study.lock(run)
        self.assertEqual(run["lock"]["best_curve"], [0] * engine.BUDGET)
        with self.assertRaises(ValueError):
            judge.score(run)
        with tempfile.TemporaryDirectory() as tmp:
            private = Path(tmp) / "judge"
            key = judge.provision(private, [task])
            result = judge.score(run, private)
            self.assertEqual(result["pack"], key)
            self.assertEqual(result["gain"], 0)
            self.assertEqual(result["baseline"], result["final"])
            with self.assertRaises(FileExistsError):
                judge.provision(private, [task])
            (private / (task.id + ".npz")).write_bytes(b"damaged")
            with self.assertRaises(ValueError):
                judge.score(run, private)
        with self.assertRaises(ValueError):
            judge.provision(report.ROOT / "forbidden", [task])

    def test_reviewed_python(self):
        task = engine.TASKS["search.dnn.ad-fields"]
        run = study.new_session(task)
        code = (report.ROOT / "example.py").read_text()
        row = study.attempt(run, {"source": code}, "Test a separate gating layer")
        self.assertIn("validation", row)
        study.lock(run, 2)
        with self.assertRaises(ValueError):
            judge.score(run)
        result = judge.score(run, reviewed=True)
        self.assertEqual(result["final_size"], 418)
        self.assertEqual(len(result["paired_quality_gains"]), 3)
        self.assertIsNone(result["pack"])

    def test_clean_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "input"
            participant.export(engine.TASKS["transfer.slm.relative"], folder)
            self.assertEqual(
                {f.name for f in folder.iterdir()},
                {"data.npz", "TASK.md", "model.py", "task.json"},
            )
            self.assertNotIn("shift", json.loads((folder / "task.json").read_text()))
            with participant.np.load(folder / "data.npz", allow_pickle=False) as arrays:
                self.assertEqual(
                    set(arrays.files), {"train_x", "train_y", "val_x", "val_y"}
                )
        for task in engine.TASKS.values():
            x = engine.public_data(task.id, "train")[0][:4]
            with torch.no_grad(), torch.random.fork_rng(devices=[]):
                torch.manual_seed(42)
                a = engine.build(task, {"config": task.baseline}).eval()(x)
                torch.manual_seed(42)
                b = engine.build(task, {"source": participant.starter(task)}).eval()(x)
                self.assertTrue(torch.equal(a, b), task.id)

    def test_catalog_and_saved_results(self):
        files = report.render()
        markdown = {name for name in files if name.endswith(".md")}
        self.assertEqual(len(markdown), len(engine.TASKS) + len(engine.SUITES))
        self.assertEqual(
            {
                p.relative_to(report.ROOT).as_posix()
                for name in engine.SUITES
                for p in (report.ROOT / name).rglob("*.md")
            },
            markdown,
        )
        # The recalibrated interaction report also publishes a generated CSV.
        # Keep the artifact check explicit; the comparison below validates its
        # full contents along with every Markdown page.
        self.assertEqual(set(files) - markdown, {"interactions/replication.csv"})
        for filename, text in files.items():
            path = report.ROOT / filename
            self.assertEqual(path.read_text(), text)
            for url in re.findall(r"\]\(([^)\s]+)\)", text):
                dest = path.parent / url.split("#")[0]
                self.assertTrue(dest.is_file(), str(dest))
