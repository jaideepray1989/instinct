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
        self.assertEqual(list(spec.SUITES), ["public", "transfer", "plateau"])
        self.assertFalse(spec.SUITES["public"].private)
        self.assertTrue(spec.SUITES["transfer"].private)
        self.assertTrue(spec.SUITES["plateau"].plateau)
        self.assertTrue(spec.SUITES["plateau"].private)
        with self.assertRaises(TypeError):
            replace(spec.SUITES["transfer"], private="false")
        with self.assertRaises(ValueError):
            replace(spec.SUITES["public"], tie_break="unknown")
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

    def test_discovery_and_filters(self):
        listing = self.cli("suites").splitlines()
        self.assertEqual(
            [r.split()[:2] for r in listing],
            [["public", "20"], ["transfer", "50"], ["plateau", "30"]],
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
            self.cli("provision", "invalid", "--suite", "public")
        with self.assertRaises(SystemExit):
            self.cli("start", "public.dnn.ad-fields", "invalid", "--plateau")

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
        self.assertEqual(covered, set(spec.SUITES))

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
