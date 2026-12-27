"""Regression tests for order-independent choices and plateau continuation scoring."""

import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest import mock

HAS_ML = all(find_spec(name) for name in ("torch", "numpy", "sklearn", "scipy"))
if HAS_ML:
    from benchmark.autoresearch import engine, judge, participant, plateau, study


@unittest.skipUnless(HAS_ML, "Requires the optional PyTorch environment")
class PlateauResearch(unittest.TestCase):
    def test_tie_breaks(self):
        def row(code, quality, size):
            return {
                "candidate": {"config": {"code": code}},
                "eligible": True,
                "gain": 0.2,
                "quality_gain": quality,
                "validation": {"parameters": size, "buffers": 0},
            }

        first = row("a", 0.01, 100)
        second = row("b", 0.02, 100)
        small = row("c", 0.01, 90)
        perf = engine.TASKS["plateau.tabular.dual-gauge"]
        quality = engine.TASKS["plateau.slm.operator"]
        for pair in ([first, second], [second, first]):
            self.assertIs(study.best_trial(perf, pair), second)
            for legacy in ("search.tabular.cultivar", "transfer.vision.grain"):
                self.assertIs(study.best_trial(engine.TASKS[legacy], pair), pair[0])
        for pair in ([first, small], [small, first]):
            self.assertIs(study.best_trial(quality, pair), small)
        # Even identical measurements should give the same choice when reordered.
        same = row("d", 0.01, 100)
        self.assertIs(
            study.best_trial(quality, [first, same]),
            study.best_trial(quality, [same, first]),
        )

    def test_screen_requires_unused_headroom(self):
        task = engine.TASKS["plateau.slm.operator"]
        measurements = [
            {"score": 1.0, "parameters": 10, "buffers": 0}
            for _ in range(plateau.SCREEN)
        ]
        with self.assertRaises(ValueError):
            plateau.screen(task, measurements)
        measurements[1]["score"] = 0.5
        start = plateau.screen(task, measurements)
        study.check_lock(start)
        tried = [r["candidate"]["config"] for r in start["trials"]]
        self.assertNotIn(plateau.panel(task)[1], tried)
        self.assertEqual(start["lock"]["best_curve"], [0] * engine.BUDGET)

    def test_resume_budget_and_explicit_choice(self):
        with self.assertRaises(ValueError):
            plateau.resume(engine.TASKS["transfer.vision.grain"])
        for task in engine.TASKS.values():
            if not task.policy.plateau:
                continue
            with self.subTest(task=task.id):
                run = plateau.resume(task)
                reference = plateau.record(task)
                self.assertEqual(run["plateau"], reference["commitment"])
                self.assertEqual(run["trials"], reference["trials"])
                self.assertEqual(len(run["trials"]), 4)
                self.assertNotIn("lock", run)
                self.assertNotIn("commitment", run)
                self.assertLessEqual(reference["lock"]["selected"], 2)
                starter = run["trials"][0]["candidate"]
                for i in range(5, 9):
                    row = study.attempt(run, starter, "Duplicate attempts cost a slot.")
                    self.assertEqual(row["trial"], i)
                    self.assertIn("error", row)
                with self.assertRaises(ValueError):
                    study.attempt(run, starter, "Exhausted budget.")
                with self.assertRaises(ValueError):
                    study.lock(run, 8)
                study.lock(run, 1)
                self.assertEqual(run["lock"]["selected"], 1)
                self.assertEqual(
                    run["lock"]["validation_best"], reference["lock"]["selected"]
                )
                self.assertEqual(study.check_lock(run), task)

    def test_incumbent_refit_delta(self):
        task = engine.TASKS["plateau.slm.operator"]
        run = plateau.resume(task)
        n = plateau.record(task)["lock"]["selected"]
        self.assertEqual(n, 2)
        incumbent = run["trials"][n - 1]
        new = next(
            c
            for c in task.grid()
            if all(c != r["candidate"]["config"] for r in run["trials"])
        )
        v = dict(incumbent["validation"], score=incumbent["validation"]["score"] - 0.05)
        with mock.patch.object(study, "evaluate", return_value=v):
            study.attempt(
                run, {"config": new}, "Probe an alternative operator encoding."
            )
        study.lock(run)
        # The starter is worse than both. Only improvements over trial 2 count.
        result = {
            "baseline": [2.0] * 3,
            "final": [0.7, 0.9, 0.8],
            "eligible": True,
            "baseline_size": 200,
            "final_size": 100,
            "refit_cpu_seconds": 0.0,
        }
        fits = [{"score": 1.0, "cpu_seconds": 0.1} for _ in range(3)]
        with mock.patch.object(
            engine, "evaluate", return_value={"fits": fits}
        ) as evaluate:
            delta = plateau.score_delta(run, result, "held-out", engine.REFITS)
            evaluate.assert_called_once_with(
                task, incumbent["candidate"], engine.REFITS, "held-out"
            )
            self.assertAlmostEqual(delta["validation_delta"], 0.05)
            self.assertAlmostEqual(delta["test_delta"], 0.2)
            self.assertTrue(delta["confirmed"])
            result["final"] = [1.1] * 3
            self.assertFalse(
                plateau.score_delta(run, result, "held-out", engine.REFITS)["confirmed"]
            )
        run["trials"][0]["hypothesis"] = "Rewritten after starting."
        with self.assertRaises(ValueError):
            plateau.score_delta(run, result, "held-out", engine.REFITS)

    def test_retained_incumbent_and_private_export(self):
        task = engine.TASKS["plateau.tabular.dual-gauge"]
        run = plateau.resume(task)
        study.lock(run)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "participant"
            participant.export(task, directory)
            info = json.loads((directory / "task.json").read_text())
            self.assertEqual(info["suite"], "plateau")
            self.assertNotIn("shift", info)
            self.assertNotIn("plateau", info)
            model = (directory / "model.py").read_text()
            self.assertNotIn("def data(", model)
            self.assertNotIn(task.shift, model)
            with participant.np.load(
                directory / "data.npz", allow_pickle=False
            ) as data:
                self.assertEqual(
                    set(data.files), {"train_x", "train_y", "val_x", "val_y"}
                )
            participant.export(task, Path(tmp) / "handoff", include_plateau=True)
            packet = json.loads((Path(tmp) / "handoff" / "task.json").read_text())
            self.assertEqual(packet["plateau"]["remaining"], 4)
            self.assertEqual(packet["plateau"]["trials"], run["trials"])
            self.assertNotIn("shift", packet)
            with self.assertRaises(ValueError):
                judge.score(run)
            private = Path(tmp) / "evaluator"
            pack = judge.provision(private, [task])
            result = judge.score(run, private)
            self.assertEqual(result["pack"], pack)
            self.assertEqual(result["plateau"]["incumbent_scores"], result["final"])
            self.assertEqual(result["plateau"]["validation_delta"], 0)
            self.assertFalse(result["plateau"]["confirmed"])

    def test_modified_history_fails_before_refit(self):
        task = engine.TASKS["plateau.gr.household"]
        run = plateau.resume(task)
        run["trials"][1]["hypothesis"] = "Changed the shared starting point."
        study.lock(run)
        with mock.patch.object(judge, "evaluate") as fit:
            with self.assertRaisesRegex(ValueError, "history differs"):
                judge.score(run)
            fit.assert_not_called()

    def test_compare_matched_scores(self):
        from benchmark.autoresearch import compare

        def score(value, track="quality"):
            return {
                "task": "plateau.slm.operator" if track == "quality" else "plateau.slm.dialogue",
                "metric": "nll",
                "track": track,
                "pack": "shared",
                "examples": 800,
                "baseline": [1.5] * 3,
                "baseline_size": 300,
                "eligible": value is not None,
                "plateau": {
                    "incumbent": 2,
                    "incumbent_scores": [1.2] * 3,
                    "incumbent_size": 250,
                    "test_delta": value,
                    "confirmed": value is not None and value > plateau.EPS,
                },
            }

        def group(*rows):
            return {r["task"]: r for r in rows}

        left = group(score(0.15), score(None, "perf"))
        right = group(score(0.0, "perf"), score(0.1))
        summary = compare.compare(left, right)
        self.assertEqual(summary["left_wins"], 1)
        self.assertEqual(summary["right_wins"], 1)
        self.assertEqual(summary["break_disagreements"], 0)
        self.assertIsNone(summary["results"][0]["margin"])
        self.assertAlmostEqual(summary["results"][1]["margin"], 0.05)
        self.assertEqual(compare.compare(left, left)["ties"], 2)
        self.assertEqual(compare.pair(score(1e-10), score(0))["winner"], "tie")
        with self.assertRaisesRegex(ValueError, "task set"):
            compare.compare(left, group(score(0.1)))
        bad = score(0.1)
        bad["plateau"]["incumbent_scores"][0] = 0.8
        with self.assertRaisesRegex(ValueError, "incumbents"):
            compare.pair(score(0.1), bad)
        with self.assertRaisesRegex(ValueError, "test pack"):
            compare.compare(group(score(0.1)), group(dict(bad, pack="other")))
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            data = json.dumps(score(0.1))
            (folder / "first.json").write_text(data)
            self.assertEqual(compare.load(folder), group(score(0.1)))
            (folder / "second.json").write_text(data)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                compare.load(folder)
