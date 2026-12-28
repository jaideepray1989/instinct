"""Audit the split, measurement boundary and paired summary of the harness suite."""

import json
import unittest
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmark.harness import data, evolution, experiment, policy, ranking, report


class Confirmation(unittest.TestCase):
    def example(self):
        base = data.Option({}, "starter", 100, (1.0, 1.0))
        change = data.Option({}, "proposed", 70, (0.8, 0.8))
        return data.Task("transfer.dnn.example", "rmse", "quality", base, (change,))

    @staticmethod
    def pack(*scores):
        return {"0": [1.0, 1.0, 1.0], "1": list(scores)}

    def test_means_majorities_and_independent_replication(self):
        task = self.example()
        win = self.pack(0.98, 0.98, 0.98)
        self.assertTrue(report.confirmed(task, 1, [win]))
        self.assertFalse(report.confirmed(task, 0, [win]))
        self.assertFalse(report.confirmed(task, 1, [self.pack(0.1, 1.1, 1.1)]))
        task = replace(task, id="discovery.dnn.example")
        better = self.pack(0.9, 0.9, 0.9)
        self.assertTrue(report.confirmed(task, 1, [better, better]))
        self.assertFalse(report.confirmed(task, 1, [better, win]))
        self.assertFalse(report.confirmed(task, 1, [better, self.pack(0.1, 0.1, 2.0)]))
        self.assertFalse(
            report.confirmed(
                replace(task, options=(replace(task.options[0], scores=(0.98, 0.98)),)),
                1,
                [better, better],
            )
        )

    def test_compression_needs_a_quality_gate_on_each_split(self):
        task = replace(self.example(), track="perf")
        self.assertTrue(report.confirmed(task, 1, [self.pack(1.05, 1.05, 1.05)]))
        self.assertFalse(report.confirmed(task, 1, [self.pack(1.06, 1.06, 1.06)]))
        bad = replace(task.options[0], scores=(1.06, 1.06))
        self.assertFalse(
            report.confirmed(
                replace(task, options=(bad,)), 1, [self.pack(0.7, 0.7, 0.7)]
            )
        )

    def test_validation_and_pack_shape(self):
        task = self.example()
        for packs in (
            [],
            [self.pack(0.98, 0.98)],
            [self.pack(0.9, 0.9, float("nan"))],
            [{"0": [1.0, 1.0, 1.0]}],
        ):
            with self.assertRaises(ValueError):
                report.outcomes(
                    {task.id: task}, {task.id: {"example": 1}}, {task.id: packs}
                )


class Study(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = data.load_tasks()

    def test_family_holdout_is_disjoint_and_exhaustive(self):
        for seed in experiment.SEEDS:
            seen = []
            for family in sorted({t.family for t in self.tasks.values()}):
                train, dev, test = experiment.split(self.tasks, family, seed)
                self.assertEqual(len(dev), experiment.DEV_SIZE)
                self.assertCountEqual(train + dev + test, self.tasks.keys())
                self.assertTrue(
                    all(self.tasks[k].family != family for k in train + dev)
                )
                self.assertTrue(all(self.tasks[k].family == family for k in test))
                seen.extend(test)
            self.assertCountEqual(seen, self.tasks.keys())

    @unittest.skipUnless(find_spec("gepa"), "Requires GEPA")
    def test_upstream_gepa_matches_the_recorded_search(self):
        plan = json.loads((report.RESULTS / "plan.json").read_text())
        orders = ranking.rankings(self.tasks)
        for fold in plan["folds"]:
            train, dev, test = experiment.split(
                self.tasks, fold["family"], fold["seed"]
            )

            def evaluate(key, agent, held_out=test):
                self.assertNotIn(key, held_out)
                task = self.tasks[key]
                trace = policy.execute(task, orders[key], agent)
                return policy.train_score(task, trace["pick"]), trace

            best, stats = evolution.optimize(
                train,
                dev,
                policy.INITIAL,
                evaluate,
                policy.Reflect(),
                3 * len(test),
                fold["seed"],
            )
            self.assertEqual(policy.encode(best), fold["gepa"])
            self.assertEqual(stats, fold["stats"])

    def test_published_records_replay(self):
        plan, picks, rows = report.load()
        self.assertEqual(len(plan["folds"]), 21)
        self.assertEqual(len(picks), 240)
        self.assertEqual(len(rows), 240)
        self.assertEqual(
            report.paired_csv(plan, picks, rows),
            (report.RESULTS / "paired.csv").read_text(encoding="utf-8"),
        )
        self.assertIn(
            report.markdown(rows),
            (report.RESULTS.parent / "README.md").read_text(encoding="utf-8"),
        )
        for arm in experiment.ARMS:
            self.assertEqual(len(report.counts(rows, arm)), 3)
        pairs = report.comparison(rows, "harness2", "gepa", draws=200)
        self.assertEqual(sum(pairs[k] for k in ("wins", "ties", "losses")), 720)

    def test_changed_locks_and_incomplete_streams_are_rejected(self):
        root = report.RESULTS
        plan = json.loads((root / "plan.json").read_text())
        with TemporaryDirectory() as d:
            folder = Path(d)
            (folder / "refits.json").write_bytes((root / "refits.json").read_bytes())
            for change in ({"lock": "broken"}, {"folds": plan["folds"][:-1]}):
                (folder / "plan.json").write_text(json.dumps({**plan, **change}))
                with self.assertRaises(ValueError):
                    report.load(folder)
