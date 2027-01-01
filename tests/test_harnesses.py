"""Regression tests for the harness-as-task benchmark and score boundary."""

import json
import tempfile
import unittest
from dataclasses import replace
from importlib.util import find_spec
from itertools import product
from pathlib import Path

from benchmark.harness import data, ranking
from benchmark.harnesses import evaluation as ev
from benchmark.harnesses import experiment as exp
from benchmark.harnesses import report, split
from benchmark.harnesses.suite import CATALOG, TASKS, Suite


class HarnessTasks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = Suite()

    def test_current_cache_uses_current_menus_in_both_studies(self):
        current = data.load_tasks(current=True)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Synthetic permutations check the binding without any new model calls.
            lines = [
                f"{i:03d} {ranking.LETTERS[: len(task.options)]}"
                for i, task in enumerate(current.values(), 1)
            ]
            for p in range(len(ranking.PROMPTS)):
                (root / f"p{p}.txt").write_text("\n".join(lines))
            cache = root / "cache.json"
            ranking.collect(root, cache, current=True)
            suite = Suite(cache)
            self.assertEqual(suite.episodes, current)
            self.assertEqual(suite.orders, ranking.rankings(current, cache))
            with self.assertRaisesRegex(ValueError, "inputs changed"):
                exp.replay(suite=suite)

    def test_one_job_per_task(self):
        self.assertEqual(len(CATALOG), 6)
        self.assertEqual(len({t.workflow for t in TASKS}), 6)
        self.assertEqual(len({t.rules for t in TASKS}), 6)
        self.assertEqual(len(self.s.episodes), 240)
        self.assertEqual(
            {part: len(ids) for part, ids in self.s.folds.items()},
            {"train": 95, "dev": 46, "test": 99},
        )
        self.assertEqual(
            set().union(*(set(self.s.examples(t)["test"]) for t in TASKS)),
            set(self.s.folds["test"]),
        )
        families = set()
        for keys in self.s.examples(CATALOG["adapter-triage"]).values():
            current = {self.s.episodes[key].family for key in keys}
            self.assertTrue(families.isdisjoint(current))
            families.update(current)
        for t in TASKS:
            train, dev, test = [
                set(self.s.examples(t)[k]) for k in ("train", "dev", "test")
            ]
            self.assertTrue(train and dev and test)
            self.assertTrue(train.isdisjoint(test | dev) and dev.isdisjoint(test))
            with self.assertRaises(ValueError):
                ev.feedback(self.s, t)(next(iter(test)), t.starter)

    @unittest.skipUnless(
        find_spec("torch") and find_spec("sklearn"), "CPU benchmark dependencies"
    )
    def test_split_rebuild_and_protocol_grouping(self):
        from benchmark.autoresearch import interactions

        self.assertEqual(split.generate(self.s.episodes), self.s.folds)
        fold = {k: part for part, keys in self.s.folds.items() for k in keys}
        shared = 0
        for task in interactions.TASKS:
            origin = interactions._DATASETS[interactions._BY_SLUG[task.slug].dataset][0]
            if origin.id in fold:
                shared += 1
                self.assertEqual(fold[task.id], fold[origin.id])
        self.assertEqual(shared, 38)

    def test_all_programs_obey_budgets_and_cannot_see_targets(self):
        for task in TASKS:
            for key in self.s.examples(task)["test"]:
                episode = self.s.episodes[key]
                orders = self.s.orders[key]

                def change(o):
                    return replace(o, scores=(o.scores[0], 1e9))

                blind = replace(
                    episode,
                    base=change(episode.base),
                    options=tuple(map(change, episode.options)),
                )
                for prompt, tools in product(task.variants["prompt"], task.rules):
                    candidate = {"prompt": prompt, "tools": tools}
                    result = ev.execute(task, episode, orders, candidate)
                    self.assertEqual(result, ev.execute(task, blind, orders, candidate))
                    calls = [r["index"] for r in result["calls"]]
                    self.assertLessEqual(len(calls), task.pilots)
                    self.assertEqual(len(set(calls)), len(calls))
                    self.assertTrue(set(calls) <= set(result["order"]))

    def test_invalid_programs_and_calls(self):
        task = CATALOG["plateau-rescue"]
        for edit in (
            {"tools": "call unknown API"},
            {"prompt": "new unaudited prompt"},
            {"key": "read_test_data"},
        ):
            with self.assertRaises(ValueError):
                task.validate({**task.starter, **edit})
        key = self.s.examples(task)["train"][0]
        for indices in ([1, 1], [0], [True], [100], [1, 2, 3, 4]):
            bad = replace(
                task,
                workflow=lambda env, rule, ids=indices: [env.pilot(i) for i in ids],
            )
            with self.assertRaises(ValueError):
                ev.execute(bad, self.s.episodes[key], self.s.orders[key], bad.starter)

    def test_external_researcher_cannot_exceed_budget(self):
        def researcher(train, dev, starter, evaluate, variants, budget, seed):
            for _ in range(budget + 1):
                evaluate(train[0], starter)
            self.fail("Extra evaluation allowed")

        with self.assertRaisesRegex(ValueError, "budget"):
            exp.research(self.s, TASKS[0], researcher, 17)

    def test_scoring_rules(self):
        def reward(name, values, output, calls=1):
            task = CATALOG[name]
            key = self.s.examples(task)["train"][0]
            item = replace(self.s.episodes[key], metric="rmse")
            return ev.reward(
                task,
                item,
                {"output": output, "reference": 1, "calls": [{}] * calls},
                values,
            )

        self.assertEqual(reward("batch-planner", [1, 3, 2, 2], [1, 2]), 0.5)
        self.assertEqual(reward("batch-planner", [1, 3, 2, 2], [2, 3]), 1)
        self.assertEqual(reward("plateau-rescue", [10, 8, 6], 1, calls=3), 0.45)
        self.assertEqual(reward("plateau-rescue", [10, 11, 12], 0), 1)
        self.assertEqual(reward("plateau-rescue", [10, 11, 12], 1), 0)
        self.assertEqual(reward("adapter-triage", [5, 3, 3, 4], 1), 0.75)
        self.assertEqual(reward("replication-reviewer", [100, 99], False), 1)
        self.assertEqual(reward("replication-reviewer", [100, 98], True), 1)
        self.assertAlmostEqual(
            ev.units(
                replace(
                    self.s.episodes[next(iter(self.s.episodes))],
                    metric="accuracy",
                    track="quality",
                ),
                0.8,
                0.802,
            ),
            1,
        )

    def test_compression_fallback_and_safety(self):
        t = CATALOG["compression-gate"]
        key = self.s.examples(t)["test"][0]
        item = self.s.episodes[key]
        item = replace(
            item,
            metric="nll",
            base=replace(item.base, size=100),
            options=(
                replace(item.options[0], size=20),
                replace(item.options[1], size=60),
            ),
        )
        self.assertEqual(ev.reward(t, item, {"output": 1}, [1, 1.06, 1.04]), 0)
        self.assertEqual(ev.reward(t, item, {"output": 2}, [1, 1.05, 1.04]), 0.5)
        self.assertEqual(ev.reward(t, item, {"output": 0}, [1, 1.06, 1.07]), 1)
        self.assertEqual(ev.reward(t, item, {"output": 1}, [1, 1.06, 1.07]), 0)

    def test_macro_uses_tasks_as_units(self):
        def group(n, score):
            scores = {str(i): score for i in range(n)}
            return {
                "starter": scores,
                **{f"{m}-{seed}": scores for m in exp.METHODS for seed in exp.SEEDS},
            }

        _, macro = report.aggregate({"small": group(1, 1), "large": group(99, 0)})
        self.assertEqual(macro, {"starter": 0.5, "gepa": 0.5, "harness2": 0.5})

    def test_replay_and_locks(self):
        results = exp.replay()
        self.assertEqual(set(results), set(CATALOG))
        _, macro = report.aggregate(results)
        self.assertEqual(
            {k: round(v * 100, 2) for k, v in macro.items()},
            {"starter": 70.40, "gepa": 68.01, "harness2": 69.73},
        )
        self.assertTrue(
            all(
                0 <= v <= 1
                for rows in results.values()
                for row in rows.values()
                for v in row.values()
            )
        )
        plan, decisions = exp.frozen(self.s, exp.RESULTS)
        self.assertEqual(exp.test_keys(decisions), self.s.folds["test"])
        for name, runs in plan["runs"].items():
            for label, record in runs.items():
                self.assertEqual(
                    decisions[name][label],
                    exp.apply(self.s, CATALOG[name], record["artifact"]),
                )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            for label in ("gepa-17", "harness2-17"):
                curve = plan["runs"]["batch-planner"][label]["stats"]["curve"]
                curve[1]["calls"] += 1
                with self.assertRaisesRegex(ValueError, "optimizer step"):
                    exp.decisions(self.s, plan)
                curve[1]["calls"] -= 1
            # Even a plan with valid development scores must match its lock.
            changed = json.loads((exp.RESULTS / "plan.json").read_text())
            changed["lock"] = "stale"
            exp._write(path / "plan.json", changed)
            with self.assertRaisesRegex(ValueError, "lock"):
                exp.frozen(self.s, folder)
            raw = json.loads((exp.RESULTS / "panels.json").read_text())
            row = next(iter(raw["measurements"].values()))[0]
            row.pop("1")
            raw["digest"] = data.digest(raw["measurements"])
            exp._write(path / "panels.json", raw)
            with self.assertRaisesRegex(ValueError, "refit panel"):
                exp.measurements(self.s, path, self.s.folds["test"])
