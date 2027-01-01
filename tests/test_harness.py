"""Check the archived menus, tool boundary, optimizer budgets and held-out refits."""

import json
import unittest
from collections import Counter
from dataclasses import replace
from importlib.util import find_spec
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from benchmark.harness import data, evolution, policy, prepare, ranking, refit

HAS_ML = all(find_spec(k) for k in ("torch", "numpy", "scipy", "sklearn"))
DISCOVERY = "discovery.tabular.phase-lock"


class Harness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = data.load_tasks()
        cls.orders = ranking.rankings(cls.tasks)

    def test_complete_menus_and_frozen_model(self):
        self.assertEqual(len(self.tasks), 240)
        self.assertEqual(Counter(t.suite for t in self.tasks.values()), data.COUNTS)
        self.assertEqual(sum(len(t.options) for t in self.tasks.values()), 1388)
        for key, task in self.tasks.items():
            options = [task.base, *task.options]
            self.assertEqual(
                len({data.digest(o.candidate) for o in options}), len(options)
            )
            self.assertNotIn(
                "unless mean validation", " ".join(o.description for o in options)
            )
            for order in self.orders[key]:
                self.assertCountEqual(order, ranking.LETTERS[: len(task.options)])

    @unittest.skipUnless(HAS_ML, "Requires task descriptions from the CPU registry")
    def test_rankings_match_the_published_model_inputs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "packets"
            ranking.export(root)
            inputs = {
                path.relative_to(root).as_posix(): path.read_text(encoding="utf-8")
                for path in root.glob("p*/*.txt")
            }
            live = Path(tmp) / "current"
            ranking.export(live, current=True)
            self.assertNotEqual(
                inputs["p0/01.txt"], (live / "p0/01.txt").read_text(encoding="utf-8")
            )
        # A change to a question, including its task description, needs new ranks.
        self.assertEqual(
            data.digest(inputs),
            "0c7fd2cb5ef9dce9e65efdf353c6707a1914d345ee42e7f642175c8101d56eee",
        )

    def test_published_inputs_are_sealed_and_separate_from_fresh_refits(self):
        current = data.load_tasks(current=True)
        self.assertEqual(current.keys(), self.tasks.keys())
        with self.assertRaisesRegex(ValueError, "menus disagree"):
            ranking.rankings(current)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "menus.jsonl"
            rows = list(data.published_research().values())
            key = rows[0]["task"]
            rows[0]["base"]["scores"][0] += 1
            path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            with (
                patch.object(data, "ARCHIVE", path),
                self.assertRaisesRegex(ValueError, "Changed published"),
            ):
                data.load_tasks()
            out = Path(tmp) / "refits"
            with self.assertRaisesRegex(ValueError, "--current"):
                refit.refit({key: {"base": 0}}, out, tasks=self.tasks)
            self.assertFalse(out.exists())

    @unittest.skipUnless(HAS_ML, "Requires the CPU benchmark dependencies")
    def test_current_interaction_uses_three_paired_harness_fits(self):
        key = "interactions.dnn.playbook-scale"
        tasks = data.load_tasks(current=True)
        with TemporaryDirectory() as tmp:
            packs = refit.refit({key: {"a": 1}}, Path(tmp) / "test", tasks=tasks)[key]
            self.assertEqual(len(packs), 1)
            self.assertEqual({k: len(v) for k, v in packs[0].items()}, {"0": 3, "1": 3})

    def test_luna_response_round_trip_and_missing_row(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(4):
                lines = [
                    f"{n:03d} {self.orders[key][i]}"
                    for n, key in enumerate(self.tasks, 1)
                ]
                (root / f"p{i}.txt").write_text("\n".join(lines))
            ranking.collect(root, root / "cache.json")
            self.assertEqual(
                ranking.rankings(self.tasks, root / "cache.json"), self.orders
            )
            (root / "p3.txt").write_text("\n".join(lines[:-1]))
            with self.assertRaisesRegex(ValueError, "Missing p3"):
                ranking.collect(root, root / "short.json")

    def test_cache_rejects_changed_menu_and_duplicate_actions(self):
        task = self.tasks[DISCOVERY]
        stale = replace(task, options=task.options[::-1])
        with self.assertRaises(ValueError):
            ranking.rankings({**self.tasks, DISCOVERY: stale})
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            record = json.loads(ranking.CACHE.read_text())
            record["orders"][DISCOVERY][0] = "AACDEF"
            path.write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                ranking.rankings(self.tasks, path)

    def test_prompt_and_execution_cannot_see_second_fit(self):
        def hide(option):
            return replace(option, scores=(option.scores[0], -98765.0))

        for key, task in self.tasks.items():
            other = replace(
                task, base=hide(task.base), options=tuple(map(hide, task.options))
            )
            for prompt, tool in product(ranking.PROMPTS, policy.TOOLS):
                harness = {"prompt": prompt, "tools": tool}
                self.assertEqual(policy.decode(policy.encode(harness)), harness)
                self.assertEqual(
                    ranking.question(task, "problem", prompt),
                    ranking.question(other, "problem", prompt),
                )
                result = policy.execute(task, self.orders[key], harness)
                self.assertEqual(
                    result, policy.execute(other, self.orders[key], harness)
                )
                seen = [call["index"] for call in result["calls"]]
                self.assertEqual(len(seen), 2)
                self.assertEqual(len(set(seen)), 2)
                self.assertIn(result["pick"], [0, *seen])

    def test_adaptive_probe_changes_direction_after_a_miss(self):
        def model(width, activation, score):
            cfg = {"config": {"width": width, "activation": activation}}
            return data.Option(cfg, "test model", width, (score, score))

        options = (model(16, "relu", 1), model(32, "relu", 2), model(64, "gelu", 3))
        harness = policy.decode([0, 2])
        for control, follow_up in [(2, 2), (1, 3)]:
            base = model(8, "relu", control)
            task = data.Task("search.dnn.test", "rmse", "quality", base, options)
            trace = policy.execute(task, ["ABC"], harness)
            self.assertEqual(trace["calls"][1]["index"], follow_up)

    def test_quality_gate_and_incumbent_fallback(self):
        task = replace(self.tasks[DISCOVERY], track="perf")
        small = replace(task.base, size=task.base.size // 2)
        self.assertIsNone(policy.gain(task, small, 1, 1.051))
        self.assertGreater(policy.gain(task, small, 1, 1.05), 0)
        poor = replace(small, scores=(2, 2))
        task = replace(
            task, base=replace(task.base, scores=(1, 1)), options=(poor, poor)
        )
        trace = policy.execute(task, ["AB"], policy.INITIAL)
        self.assertEqual(trace["pick"], 0)
        self.assertEqual(policy.train_score(task, 0), 1)
        self.assertEqual(policy.train_score(task, 1), 0)

    def test_only_legal_locks_and_shared_refits(self):
        for bad in (True, -1, 7, "1", {"source": "unreviewed"}):
            with self.assertRaises(ValueError):
                refit._models({DISCOVERY: {"a": bad}}, self.tasks)
        models = refit._models({DISCOVERY: {"a": 2, "b": 2}}, self.tasks)
        self.assertEqual(set(models[DISCOVERY]), {0, 2})

    @unittest.skipUnless(HAS_ML, "Requires the CPU benchmark dependencies")
    def test_regenerate_one_ada_menu_and_refit_on_two_packs(self):
        run = prepare._measure(DISCOVERY)
        models = {o.candidate["source"]: o.size for o in self.tasks[DISCOVERY].options}
        self.assertEqual(
            {
                o.candidate["source"]: o.size
                for o in map(data._option, run["trials"][2:])
            },
            models,
        )
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "round"
            picks = {DISCOVERY: {"a": 1, "b": 1}}
            packs = refit.refit(picks, out)[DISCOVERY]
            self.assertEqual(
                json.loads((out / "lock.json").read_text())["digest"],
                data.digest(picks),
            )
            self.assertEqual(
                len(set(json.loads((out / "packs.json").read_text()).values())), 2
            )
            self.assertEqual(len(packs), 2)
            for pack in packs:
                self.assertEqual(set(pack), {"0", "1"})
                self.assertTrue(all(len(scores) == 3 for scores in pack.values()))

    @unittest.skipUnless(find_spec("gepa"), "Requires GEPA")
    def test_gepa_dev_reservation_and_reflection_boundary(self):
        train, dev = list(self.tasks)[:3], list(self.tasks)[3:5]
        calls, batches = [], []

        def evaluate(key, candidate):
            calls.append(key)
            trace = policy.execute(self.tasks[key], self.orders[key], candidate)
            return float(candidate != policy.INITIAL), trace

        mutate = policy.Reflect()

        def reflect(parent, field, examples):
            batches.append({ex["task_id"] for ex in examples})
            return mutate(parent, field, examples)

        args = (policy.INITIAL, evaluate, reflect, 12, 42)
        with self.assertRaises(ValueError):
            evolution.optimize(train, train[:1], *args)
        _, stats = evolution.optimize(train, dev, *args)
        self.assertTrue(batches)
        self.assertTrue(all(batch <= set(train) for batch in batches))
        self.assertTrue(set(calls) <= set(train + dev))
        self.assertEqual(stats["calls"], len(calls))
        self.assertLessEqual(len(calls), 12)
        self.assertEqual(stats["best_score"], 1)
        self.assertEqual(sum(k in dev for k in calls), len(dev) * stats["candidates"])

    @unittest.skipUnless(find_spec("harness2"), "Requires Google Harness²")
    def test_harness2_four_executions_and_stream_memory(self):
        from benchmark.harness import google

        ids = list(self.tasks)[:2]
        calls, history = [], []

        def execute(key, candidate):
            calls.append(key)
            return policy.execute(self.tasks[key], self.orders[key], candidate)

        def edit(key, stage, initial, runs, memory):
            if stage == "inv1":
                history.append((key, len(memory)))
            return policy.edit(key, stage, initial, runs, memory)

        with TemporaryDirectory() as tmp:
            for i in range(2):
                root = Path(tmp) / str(i)
                selected = google.optimize(ids, policy.INITIAL, execute, edit, root)
                self.assertEqual(list(selected), ids)
                self.assertEqual(Counter(calls), dict.fromkeys(ids, 4))
                calls.clear()
                with self.assertRaises(ValueError):
                    google.optimize(ids, policy.INITIAL, execute, edit, root)
        self.assertEqual(history, [(ids[0], 0), (ids[1], 1)] * 2)
