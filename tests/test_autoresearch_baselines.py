"""Fast protocol checks for architecture policy comparisons."""

import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest import mock

HAS_ML = all(find_spec(name) for name in ("torch", "numpy", "sklearn", "scipy"))
if HAS_ML:
    from benchmark.autoresearch import baselines, engine, judge, plateau, study


def validation(task, candidate, seeds, data):
    index = list(task.grid()).index(candidate["config"])
    return {"score": 1 - index * 0.0001, "parameters": 40, "buffers": 0}


@unittest.skipUnless(HAS_ML, "Requires the optional PyTorch environment")
class BaselineResearch(unittest.TestCase):
    def setUp(self):
        self.task = engine.TASKS["search.dnn.ad-fields"]
        for patcher in (
            mock.patch.object(study, "public_data", return_value=None),
            mock.patch.object(study, "evaluate", side_effect=validation),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_reproducible_distinct_actions(self):
        for policy in baselines.POLICIES:
            with self.subTest(policy=policy):
                run = baselines.search(self.task, policy, 3)
                self.assertEqual(run, baselines.search(self.task, policy, 3))
                self.assertEqual(study.check_lock(run), self.task)
                configs = [r["candidate"]["config"] for r in run["trials"]]
                self.assertEqual(
                    len(configs), 1 if policy == "no-change" else engine.BUDGET
                )
                self.assertEqual(len(set(map(study.digest, configs))), len(configs))
                if policy == "greedy":
                    self.assertEqual(
                        sum(configs[0][k] != configs[1][k] for k in configs[0]), 1
                    )
        self.assertNotEqual(
            baselines.search(self.task, "random", 3),
            baselines.search(self.task, "random", 4),
        )

    def test_continuation_starts_with_exact_prefix(self):
        task = engine.TASKS["plateau.gr.household"]
        for name in baselines.POLICIES:
            run = baselines.search(task, name, 1, resume=True)
            prefix = plateau.check_prefix(run)
            if name == "no-change":
                self.assertEqual(run["lock"]["selected"], prefix["lock"]["selected"])
                self.assertEqual(len(run["trials"]), plateau.PREFIX)
            else:
                self.assertEqual(len(run["trials"]), engine.BUDGET)
                configs = {study.digest(r["candidate"]) for r in run["trials"]}
                self.assertEqual(len(configs), engine.BUDGET)

    def test_all_locked_before_judging(self):
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d) / "run"

            def score(run, pack):
                rows = list(
                    map(json.loads, (dest / "search.jsonl").read_text().splitlines())
                )
                self.assertEqual(len(rows), 10)
                for row in rows:
                    study.check_lock(row["run"])
                return {
                    "task": run["task"],
                    "commitment": run["commitment"],
                    "pack": pack,
                    "assessment": {
                        "confirmed": False,
                        "delta": 0.0,
                        "supported": False,
                    },
                }

            with mock.patch.object(judge, "score", side_effect=score):
                report = baselines.benchmark(
                    dest, [self.task.id], list(baselines.POLICIES), [1, 2]
                )
            self.assertEqual(json.loads((dest / "summary.json").read_text()), report)
            self.assertEqual(len((dest / "refits.jsonl").read_text().splitlines()), 10)
            self.assertTrue(
                all(p["task_bootstrap_95"] is None for p in report["pairs"])
            )
            with self.assertRaises(FileExistsError):
                baselines.benchmark(dest, [self.task.id], ["random"], [1])
            with self.assertRaisesRegex(ValueError, "private test pack"):
                baselines.benchmark(dest, ["plateau.gr.household"], ["random"], [1])
            with self.assertRaisesRegex(ValueError, "continuation"):
                baselines.benchmark(dest, [self.task.id], ["random"], [1], resume=True)

    def test_paired_task_bootstrap(self):
        tasks = [self.task.id, "search.gr.session-turn"]
        policies = ["greedy", "random"]
        rows = []
        for policy in policies:
            for task in tasks:
                for seed in [3, 4]:
                    success = policy == "greedy" and seed == 3
                    assessment = {
                        "confirmed": success,
                        "supported": False,
                        "delta": 0.025 if success else None,
                    }
                    rows.append(
                        {
                            "task": task,
                            "seed": seed,
                            "policy": policy,
                            "score": {"assessment": assessment},
                        }
                    )
        report = baselines.summarize(rows, policies, tasks, [3, 4])
        self.assertEqual(report["pairs"][0]["rate_difference"], 0.5)
        self.assertEqual(report["pairs"][0]["task_bootstrap_95"], [0.5, 0.5])
        self.assertEqual(report["policies"]["random"]["no_credit"], 4)
        self.assertIsNone(
            report["policies"]["random"]["by_task"][self.task.id]["mean_eligible_delta"]
        )
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            baselines.summarize(rows[:-1], policies, tasks, [3, 4])
