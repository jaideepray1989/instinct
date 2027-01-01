"""Exercise Lite orchestration offline, without Kaggle credentials or containers."""

import csv
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from integrations.mlebench import ada
from integrations.mlebench import evaluate as lite


class LiteRunner(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.repo = self.root / "mle bench"
        self.data = self.root / "data"
        self.out = self.root / "study"
        self.inputs = self.root / "inputs"
        self.split = self.repo / "experiments/splits/low.txt"
        self.split.parent.mkdir(parents=True)
        self.split.write_text("a\nb\n")
        self.enterContext(
            patch.object(lite, "LITE_SHA256", hashlib.sha256(b"a\nb").hexdigest())
        )
        for task in ("a", "b"):
            board = self.repo / "mlebench/competitions" / task / "leaderboard.csv"
            board.parent.mkdir(parents=True)
            board.write_text("score\n1\n")
            for tag in ("public", "private"):
                (self.data / task / "prepared" / tag).mkdir(parents=True)
        self.stdout = self.enterContext(redirect_stdout(io.StringIO()))

    def study(self, *extra):
        args = [
            "--mlebench",
            str(self.repo),
            "--agent",
            "new",
            "--out",
            str(self.out),
            "--data-dir",
            str(self.data),
            *extra,
        ]
        lite.run(lite.parse_args(args))

    def predict(self, agent, repeat, task, content):
        folder = self.inputs / agent / str(repeat) / task
        folder.mkdir(parents=True)
        path = folder / "submission.csv"
        path.write_text(content)
        return path

    def grader(self, root, cmd, log):
        self.assertEqual(root, self.repo)
        self.assertEqual(cmd[1:4], ["-m", "mlebench.cli", "grade"])
        self.assertEqual(cmd[cmd.index("--data-dir") + 1], str(self.data))
        manifest = Path(cmd[cmd.index("--submission") + 1])
        rows = []
        for line in manifest.read_text().splitlines():
            item = json.loads(line)
            path = item["submission_path"]
            if path:
                self.assertTrue(Path(path).is_relative_to(self.out / "submissions"))
            value = Path(path).read_text() if path else ""
            valid = value in ("gold", "plain")
            rows.append(
                {
                    "competition_id": item["competition_id"],
                    "score": 0.8 if valid else None,
                    "submission_exists": bool(path),
                    "valid_submission": valid,
                    "any_medal": value == "gold",
                    "gold_medal": value == "gold",
                    "silver_medal": False,
                    "bronze_medal": False,
                    "above_median": valid,
                    "is_lower_better": False,
                }
            )
        folder = Path(cmd[cmd.index("--output-dir") + 1])
        report = folder / "time_grading_report.json"
        lite.write_json(report, {"competition_reports": list(reversed(rows))})
        return report

    def test_plan_only_and_split_guard(self):
        with patch.object(lite, "execute") as execute:
            self.study("--dry-run", "--repeats", "3", "--baseline", "old")
            self.assertEqual(json.loads(self.stdout.getvalue())["attempts"], 12)
            self.assertFalse(self.out.exists())
            execute.assert_not_called()
        self.assertEqual(lite.select(self.repo, None, ["b"]), ["a"])
        with self.assertRaises(ValueError):
            lite.select(self.repo, None, ["a", "b"])
        for requested in (["other"], ["a", "a"]):
            with self.assertRaises(ValueError):
                lite.select(self.repo, requested)
        self.split.write_text("a\nb\nc")
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            self.study("--dry-run")

    def test_ada_uses_same_selection_and_separate_repeat_seeds(self):
        args = [
            "--mlebench",
            str(self.repo),
            "--data-dir",
            str(self.data),
            "--out",
            str(self.out),
            "--exclude",
            "b",
            "--repeats",
            "2",
        ]
        with patch.object(ada, "run") as run:
            ada.main(args)
            self.assertEqual(
                [call.args for call in run.call_args_list],
                [
                    ("a", self.data / "a/prepared/public", self.out, 1, 2026),
                    ("a", self.data / "a/prepared/public", self.out, 2, 2027),
                ],
            )
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                ada.main([*args, "--competition", "a"])

    def test_paired_reports_count_missing_and_invalid_in_every_repeat(self):
        self.predict("new", 1, "a", "gold")
        self.predict("new", 1, "b", "gold")
        self.predict("new", 2, "b", "invalid")
        self.predict("old", 1, "b", "plain")
        self.predict("old", 2, "a", "gold")
        with patch.object(lite, "execute", side_effect=self.grader):
            self.study(
                "--baseline", "old", "--repeats", "2", "--submissions", str(self.inputs)
            )
        summary = json.loads((self.out / "summary.json").read_text())
        agent = summary["agents"]["new"]
        self.assertEqual(agent["mean_any_medal_pct"], 50)
        self.assertAlmostEqual(agent["sem_pp"], 50)
        self.assertEqual(agent["draws"][1]["invalid"], 1)
        self.assertEqual(agent["draws"][1]["missing"], 1)
        pair = summary["comparison"]
        self.assertEqual(
            (pair["wins"], pair["ties"], pair["losses"], pair["delta_pp"]),
            (2, 1, 1, 25),
        )
        with (self.out / "results.csv").open() as f:
            self.assertEqual(len(list(csv.DictReader(f))), 8)
        with self.assertRaises(FileExistsError):
            self.study("--submissions", str(self.inputs))

    def test_registered_agents_finish_before_grading_and_failures_surface(self):
        launches = []

        def upstream(root, cmd, log):
            if cmd[1] != "run_agent.py":
                self.assertEqual(launches, ["new", "old/dev"])
                return self.grader(root, cmd, log)
            agent = cmd[cmd.index("--agent-id") + 1]
            launches.append(agent)
            self.assertEqual(
                Path(cmd[cmd.index("--competition-set") + 1]).read_text(), "a\n"
            )
            self.assertEqual(cmd[cmd.index("--n-seeds") + 1], "1")
            group = f"2026-01-01T00-00-0{len(launches)}-GMT_run-group_dummy"
            log.write_text(f"[run_agent.py:99] Launching run group: {group}\n")
            folder = root / "runs" / group
            submit = folder / "a_1234" / "submission"
            submit.mkdir(parents=True)
            (submit / "submission.csv").write_text("gold")
            lite.write_json(
                folder / "metadata.json",
                {"run_group": group, "runs": {"a_1234": {"success": agent == "new"}}},
            )

        with (
            patch.object(lite, "execute", side_effect=upstream),
            self.assertRaisesRegex(ValueError, "Agent runs failed"),
        ):
            self.study("--baseline", "old/dev", "--competition", "a")
        summary = json.loads((self.out / "summary.json").read_text())
        self.assertIsNone(summary["agents"]["new"]["sem_pp"])
        self.assertEqual(summary["agents"]["old/dev"]["draws"][0]["failed"], 1)
        self.assertEqual(summary["comparison"]["wins"], 1)

    def test_rejects_duplicate_grades(self):
        self.predict("new", 1, "a", "gold")

        def broken(*args):
            path = self.grader(*args)
            rows = json.loads(path.read_text())["competition_reports"]
            lite.write_json(path, {"competition_reports": [rows[0], rows[0]]})

        with (
            patch.object(lite, "execute", side_effect=broken),
            self.assertRaisesRegex(ValueError, "one row"),
        ):
            self.study("--submissions", str(self.inputs))
        self.assertFalse((self.out / "summary.json").exists())

    def test_reject_linked_predictions_and_unsafe_ids(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.study("--baseline", "../other")
        p = self.predict("new", 1, "a", "plain")
        (p.parent.parent / "b").symlink_to(p.parent, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "linked submission"):
            self.study("--submissions", str(self.inputs))


@unittest.skipUnless(find_spec("numpy"), "Ada requires NumPy")
class AdaIntegration(unittest.TestCase):
    def test_unchanged_proposer_uses_validation_and_restores_priors(self):
        from examples.researchers.policies import ada_grid

        priors = ada_grid.HINTS.copy()
        history = []
        scores = iter([5, 6, 4, 3, 2, 1, 2, 1])
        choices = {"features": ["a", "b", "c"], "model": ["a", "b", "c", "d"]}
        with (
            redirect_stdout(io.StringIO()),
            patch.object(ada_grid, "propose", wraps=ada_grid.propose) as propose,
        ):
            best = ada.search(
                "external", choices, "Test", lambda _: next(scores), history
            )
        self.assertEqual(propose.call_count, 7)
        self.assertEqual(
            history[0]["candidate"]["config"], {"features": "c", "model": "d"}
        )
        self.assertEqual(best, history[5]["candidate"]["config"])
        self.assertEqual(
            len({tuple(row["candidate"]["config"].values()) for row in history}), 8
        )
        self.assertEqual(ada_grid.HINTS, priors)
        with self.assertRaises(ValueError):
            ada.search("external", choices, "Test", lambda _: float("nan"), [])
        self.assertEqual(ada_grid.HINTS, priors)

    @unittest.skipUnless(
        all(find_spec(dep) for dep in ("pandas", "scipy", "PIL", "sklearn")),
        "optional Lite dependencies",
    )
    def test_short_whale_clips_have_finite_features(self):
        import numpy as np

        from integrations.mlebench.ada_other import _whale_features

        for length in (539, 4000):
            features = _whale_features(np.arange(length).reshape(-1, 1))
            self.assertEqual(features.shape, (3 * 64 + 8 * 20,))
            self.assertTrue(np.isfinite(features).all())

    @unittest.skipUnless(
        all(find_spec(dep) for dep in ("pandas", "scipy", "PIL", "sklearn")),
        "optional Lite dependencies",
    )
    def test_public_only_agent_writes_two_gradeable_csvs(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            public = Path(tmp) / "public"
            public.mkdir()
            train = "id,text,author\n" + "".join(
                f"{i},sentence repeated class{(i % 3)} word{i % 6},author{i % 3}\n"
                for i in range(90)
            )
            (public / "train.csv").write_text(train)
            (public / "test.csv").write_text(
                "id,text\nX,word2 sentence\nY,word1 sentence\n"
            )
            task = "spooky-author-identification"
            out = Path(tmp) / "predictions"
            ada.run(task, public, out, 1, 2026)
            report = json.loads((out / "Ada" / "1" / task / "trials.json").read_text())
            self.assertEqual(len(report["trials"]), 8)
            for arm in ("Ada", "Initial"):
                with (out / arm / "1" / task / "submission.csv").open() as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual([r.pop("id") for r in rows], ["X", "Y"])
                for row in rows:
                    self.assertAlmostEqual(sum(map(float, row.values())), 1.0, places=5)
            with self.assertRaises(FileExistsError):
                ada.run(task, public, out, 1, 2026)
