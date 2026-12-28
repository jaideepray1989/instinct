"""Check the public task namespace, example files and archived evaluation inputs."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from unittest import mock

from benchmark.autoresearch import spec

HAS_ML = all(find_spec(name) for name in ("torch", "numpy", "sklearn", "scipy"))
if HAS_ML:
    from benchmark.autoresearch import __main__, engine, judge, plateau, study


class Settings(unittest.TestCase):
    def test_settings(self):
        self.assertEqual(
            list(spec.SUITES),
            ["search", "transfer", "plateau", "diagnosis", "discovery", "interactions"],
        )
        self.assertFalse(spec.SUITES["search"].private)
        self.assertTrue(spec.SUITES["transfer"].private)
        self.assertTrue(spec.SUITES["plateau"].plateau)
        self.assertTrue(spec.SUITES["plateau"].private)
        with self.assertRaises(TypeError):
            replace(spec.SUITES["transfer"], private="false")
        with self.assertRaises(ValueError):
            replace(spec.SUITES["search"], tie_break="unknown")
        with self.assertRaises(ValueError):
            replace(spec.PROTOCOL, public_refit_seeds=spec.PROTOCOL.validation_seeds)
        with self.assertRaises(ValueError):
            replace(spec.PROTOCOL, batch_size=0)


@unittest.skipUnless(HAS_ML, "Requires the optional PyTorch environment")
class NamedSuites(unittest.TestCase):
    @staticmethod
    def cli(*args):
        buf = io.StringIO()
        with (
            mock.patch.object(sys, "argv", ["autoresearch", *map(str, args)]),
            redirect_stdout(buf),
            redirect_stderr(buf),
        ):
            __main__.cli()
        return buf.getvalue()

    def test_all_tasks_available_without_retrieval_assets(self):
        with mock.patch.object(Path, "is_file", return_value=False):
            self.assertEqual(len(self.cli("list").splitlines()), 240)
            for task in (
                "search.dnn.support-search",
                "interactions.dnn.playbook-scale",
            ):
                with self.subTest(task=task):
                    spec = json.loads(self.cli("show", task))
                    self.assertEqual(spec["train_shape"], [1536, 14, 5])
                    self.assertTrue(spec["source"].startswith("Simulated "))
            with mock.patch.object(judge, "provision") as provision:
                self.cli("provision", "private", "--suite", "interactions")
                selected = provision.call_args.args[1]
                self.assertEqual(len(selected), 40)
                self.assertIn(
                    "interactions.dnn.playbook-scale", [t.id for t in selected]
                )

    def test_repository_based_search_sessions_are_retired(self):
        old_protocols = {
            "search.dnn.support-search": "e73a982dad000326d0cea3f990d19ef8f0c6e2a46500a00c989d1efa8be792cb",
            "interactions.dnn.playbook-scale": "aa6edbba21ec9cd6d3d112956e833500adaf0efb875c52322d62bc9d48b7704f",
        }
        for task_id, previous in old_protocols.items():
            with self.subTest(task=task_id):
                task = engine.TASKS[task_id]
                run = {"task": task_id, "protocol": previous, "trials": []}
                with self.assertRaisesRegex(ValueError, "protocol changed"):
                    study.attempt(run, {"config": task.baseline}, "Use prior workload")

    def test_first_search_version_is_read_only(self):
        saved = (plateau.ROOT / "retired-search.jsonl").read_text().splitlines()
        runs = {run["task"]: run for run in map(json.loads, saved)}
        self.assertEqual(set(runs), set(engine.RETIRED))
        # Version two reuses the first of these names and drops the second.
        for key in ("search.dnn.ad-fields", "search.tabular.progression"):
            with self.subTest(task=key):
                run = runs[key]
                task = study.check_lock(run)
                self.assertEqual(task.steps, 96)
                self.assertIsNot(task, engine.TASKS.get(key))
                with self.assertRaisesRegex(ValueError, "retired task version"):
                    judge.score(run)
                open_run = {k: run[k] for k in ("task", "protocol")}
                open_run["trials"] = run["trials"][:1]
                with self.assertRaisesRegex(ValueError, "retired task version"):
                    study.attempt(open_run, {"config": task.baseline}, "Continue")

    def test_prediction_commands_persist_before_trial(self):
        for name, task, flag, choice in [
            ("diagnose", "diagnosis.dnn.probe-244f47", "--cause", "E"),
            ("predict", "interactions.slm.byte-bigrams", "--effect", "synergy"),
        ]:
            with self.subTest(task=task), tempfile.TemporaryDirectory() as folder:
                run = Path(folder) / "run.json"
                row = json.loads(self.cli("start", task, run))
                self.assertIn("validation", row)
                self.assertIn("causes" if name == "diagnose" else "effects", row)
                prediction = json.loads(
                    self.cli(
                        name,
                        run,
                        flag,
                        choice,
                        "--evidence",
                        "Compare the starter representations.",
                    )
                )
                self.assertEqual(prediction["choice"], choice)
                self.assertEqual(json.loads(run.read_text())["prediction"], prediction)
                with self.assertRaises(ValueError):
                    self.cli(name, run, flag, choice, "--evidence", "Try again")

    def test_discovery_and_filters(self):
        listing = self.cli("suites").splitlines()
        self.assertEqual(
            [r.split()[:2] for r in listing],
            [
                ["search", "20"],
                ["transfer", "50"],
                ["plateau", "30"],
                ["diagnosis", "50"],
                ["discovery", "50"],
                ["interactions", "40"],
            ],
        )
        self.assertEqual(
            [r.split()[0] for r in self.cli("list").splitlines()], engine.task_ids()
        )
        selected = self.cli(
            "list", "--suite", "plateau", "--track", "quality", "--family", "slm"
        )
        self.assertIn("plateau.slm.statement", selected)
        self.assertEqual(len(selected.splitlines()), 4)
        with self.assertRaises(SystemExit):
            self.cli("provision", "invalid", "--suite", "search")
        with self.assertRaises(SystemExit):
            self.cli("start", "search.dnn.ad-fields", "invalid", "--plateau")

    def test_search_alias_and_archived_receipt(self):
        current = "search.dnn.ad-fields"
        previous = "public.dnn.ad-fields"
        self.assertEqual(
            self.cli("list", "--suite", "public"), self.cli("list", "--suite", "search")
        )
        self.assertEqual(json.loads(self.cli("show", previous))["id"], current)

        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "session.json"
            self.cli("start", previous, file)
            run = json.loads(file.read_text())
            self.assertEqual(run["task"], current)
            # Previously saved journals keep their original task string in the receipt.
            run["task"] = previous
            file.write_text(json.dumps(run))
            prior_config = spec.CONFIGS / "examples" / (previous + ".json")
            self.cli(
                "trial",
                file,
                "--config-file",
                prior_config,
                "--hypothesis",
                "Log scaling should stabilize numeric fields.",
            )
            self.cli("lock", file)
            saved = json.loads(file.read_text())
            self.assertEqual(saved["task"], previous)
            self.assertEqual(study.check_lock(saved).id, current)
            self.assertEqual(
                saved["trials"][1]["candidate"]["config"],
                {"features": "log", "width": "32"},
            )
            saved["task"] = current
            with self.assertRaises(ValueError):
                study.check_lock(saved)

    def test_example_submissions(self):
        covered = set()
        examples = spec.CONFIGS / "examples"
        with tempfile.TemporaryDirectory() as tmp:
            for file in sorted(examples.glob("*.json")):
                task = engine.TASKS[file.stem]
                covered.add(task.suite)
                run = Path(tmp) / file.name
                options = ["--plateau"] if task.policy.plateau else []
                self.cli("start", task.id, run, *options)
                result = json.loads(
                    self.cli(
                        "trial",
                        run,
                        "--config-file",
                        file,
                        "--hypothesis",
                        "Check the proposed architecture.",
                    )
                )
                self.assertEqual(result["trial"], 5 if options else 2)
                self.assertEqual(
                    result["candidate"]["config"], json.loads(file.read_text())
                )
                self.assertIn("validation", result)
                self.assertEqual(json.loads(run.read_text())["task"], task.id)
        self.assertEqual(covered, {"search", "transfer", "plateau"})

    def test_settings_affect_protocol(self):
        task = engine.TASKS["plateau.slm.statement"]
        original = study.fingerprint(task)
        with mock.patch.object(
            study, "PROTOCOL", replace(spec.PROTOCOL, batch_size=16)
        ):
            self.assertNotEqual(study.fingerprint(task), original)
        with mock.patch.dict(
            spec.SUITES, {task.suite: replace(task.policy, tie_break="first")}
        ):
            self.assertNotEqual(study.fingerprint(task), original)

    def test_archived_plateau_and_pack(self):
        task = engine.TASKS["plateau.slm.statement"]
        key = engine.archive_id(task)
        old = plateau.record(task)
        old["task"] = key
        del old["commitment"]
        run = {
            "task": key,
            "protocol": old["protocol"],
            "plateau": study.digest(old),
            "trials": old["trials"],
        }
        study.lock(run)
        self.assertEqual(study.check_lock(run), task)
        plateau.check_prefix(run)
        with tempfile.TemporaryDirectory() as tmp:
            pack = Path(tmp) / "pack"
            self.cli("provision", pack, "--suite", "plateau")
            manifest = pack / "manifest.json"
            tasks = json.loads(manifest.read_text())
            self.assertEqual(
                set(tasks),
                {t.id for t in engine.TASKS.values() if t.suite == "plateau"},
            )
            prior = {key: tasks[task.id]}
            manifest.write_text(json.dumps(prior))
            (pack / (task.id + ".npz")).rename(pack / (key + ".npz"))
            _, _, receipt = judge.private_data(task, pack)
            self.assertEqual(receipt, study.digest(prior))
