"""Test the CLI both before installation and with the CPU reference stack."""

import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from statistics import mean
from unittest import mock

from benchmark.autoresearch import __main__ as app

ROOT = Path(__file__).resolve().parents[1]
HAS_ML = all(find_spec(name) for name in ("torch", "numpy", "sklearn", "scipy"))


class UninstalledCLI(unittest.TestCase):
    @staticmethod
    def run_bare(*args):
        # -E and -S prevent an active venv or PYTHONPATH from supplying dependencies.
        return subprocess.run(
            [sys.executable, "-ES", "-m", "benchmark.autoresearch", *args],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
            timeout=15,
        )

    def test_help_needs_only_the_standard_library(self):
        for command in [(), ("demo",), ("list",), ("trial",), ("score",)]:
            with self.subTest(command=command):
                result = self.run_bare(*command, "--help")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("python -m benchmark.autoresearch", result.stdout)

    def test_missing_stack_shows_the_install_command(self):
        result = self.run_bare("demo")
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("Traceback", result.stderr)
        self.assertIn("Linux x86-64", result.stderr)
        self.assertIn("Python 3.12", result.stderr)
        self.assertIn(
            "python -m pip install -r benchmark/autoresearch/requirements.txt",
            result.stderr,
        )


@unittest.skipUnless(HAS_ML, "Requires the optional PyTorch environment")
class PublicDemo(unittest.TestCase):
    @staticmethod
    def cli(*args):
        with (
            mock.patch.object(sys, "argv", ["autoresearch", *map(str, args)]),
            redirect_stdout(io.StringIO()) as output,
        ):
            app.cli()
        return output.getvalue()

    def test_demo_matches_public_refits_and_preserves_results(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "new" / "score.json"
            text = self.cli("demo", "--out", out)
            original = out.read_bytes()
            result = json.loads(original)
            self.assertEqual(result["task"], "search.dnn.ad-fields")
            self.assertIsNone(result["pack"])
            self.assertEqual(result["selected"], 2)
            self.assertEqual(result["metric"], "nll")
            self.assertEqual(result["baseline_size"], result["final_size"])
            self.assertEqual(len(result["final"]), 3)
            # Raw heavy-tailed fields amplify differences between CPU kernels.
            # Refit both exact configurations on this machine's public split.
            from benchmark.autoresearch import engine

            task = engine.TASKS[result["task"]]
            split = engine.public_data(task.id, "test")
            for name, features in (("baseline", "raw"), ("final", "log")):
                candidate = {"config": {"features": features, "width": "32"}}
                fits = engine.evaluate(task, candidate, engine.REFITS, split)["fits"]
                self.assertEqual(result[name], [fit["score"] for fit in fits])
            gains = [
                a - b for a, b in zip(result["baseline"], result["final"], strict=True)
            ]
            wins = sum(gain > 0 for gain in gains)
            assessment = result["assessment"]
            self.assertEqual(result["paired_quality_gains"], gains)
            self.assertEqual(assessment["quality_wins"], wins)
            self.assertGreaterEqual(wins, 2)
            self.assertGreaterEqual(mean(gains), 0.01 * mean(result["baseline"]))
            self.assertTrue(assessment["confirmed"])
            supported = (
                assessment["paired_quality_interval"][0] >= assessment["test_minimum"]
            )
            self.assertEqual(assessment["supported"], supported)
            self.assertIn(
                f"{mean(result['baseline']):.4f} -> {mean(result['final']):.4f}", text
            )
            self.assertIn(f"{wins}/3", text)
            self.assertIn("confirmed=True", text)
            self.assertIn(f"supported={supported}", text)
            with self.assertRaisesRegex(ValueError, "overwrite"):
                self.cli("demo", "--out", out)
            self.assertEqual(out.read_bytes(), original)

    def test_rejects_unknown_family_after_lazy_import(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.cli("list", "--family", "nonexistent")
