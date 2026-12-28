"""Check provenance, model isolation, executable policies and offline scoring."""

import json
import tempfile
import unittest
from collections import Counter
from itertools import chain, product
from pathlib import Path
from unittest.mock import patch

from benchmark.harnesses import experiment, report
from benchmark.harnesses.oss import packets, policies, scoring, sources, suite


class ToolHarnesses(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = suite.Suite()
        cls.rows = packets.cases()

    def test_disjoint_cases_and_balanced_gates(self):
        self.assertEqual(len(self.rows), 240)
        self.assertEqual(len(suite.CATALOG), 6)
        self.assertEqual(len({row["source"].split(":")[0] for row in self.rows}), 240)
        self.assertEqual(
            Counter(row["split"] for row in self.rows),
            {"train": 94, "dev": 52, "test": 94},
        )
        for name, task in suite.CATALOG.items():
            parts = self.panel.examples(task)
            evaluate = self.panel.feedback(task)
            for key in parts["test"]:
                with self.assertRaisesRegex(ValueError, "train/development"):
                    evaluate(key, task.starter)
            if name in ("bfcl-relevance", "when2call-clarify"):
                for keys in parts.values():
                    counts = Counter(self.panel.episodes[k]["target"] for k in keys)
                    self.assertEqual(len(set(counts.values())), 1)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            suite.validate([*self.rows, dict(self.rows[0], source="other")])

    def test_blind_packets_and_coverage(self):
        record = json.loads(packets.CACHE.read_text(encoding="utf-8"))
        self.assertEqual(len(self.panel.answers), 240)
        self.assertEqual(sum(map(len, self.panel.answers.values())), 720)
        self.assertEqual(
            sum(
                output is None
                for group in self.panel.answers.values()
                for _, output in group
            ),
            14,
        )
        changed = [
            dict(row, target="SECRET", split="SECRET", source="SECRET")
            for row in self.rows
        ]
        self.assertEqual(packets.public(changed), packets.public(self.rows))
        altered = [dict(self.rows[0], question="changed"), *self.rows[1:]]
        with self.assertRaises(ValueError):
            packets.responses(altered, record)
        record["answers"][0].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            packets.responses(self.rows, record)
        for response in ([2, 3, []], [1, True, []], [1, 0, "decline"]):
            with self.assertRaises(ValueError):
                packets.unpack(self.rows[0], 1, response)

    def test_rebuild_cache_and_reject_changed_source_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            packets.export(path / "queries")
            self.assertEqual(len(list((path / "queries").glob("*/*.txt"))), 60)
            raw = json.loads(packets.CACHE.read_text(encoding="utf-8"))
            for i, batch in enumerate(raw["answers"]):
                (path / f"p{i}.jsonl").write_text(
                    sources.encode(batch), encoding="utf-8"
                )
            packets.collect(path, path / "answers.json", "fixture", "test")
            local = suite.Suite(path / "answers.json")
            self.assertEqual(local.answers, self.panel.answers)
            self.assertEqual(local.model, "fixture")
            self.assertNotEqual(local.inputs, self.panel.inputs)
            (path / "api.json").write_text("[]")
            with self.assertRaisesRegex(ValueError, "checksum"):
                sources.read(path, "api.json")

    def test_references_are_data(self):
        for request in (
            "[Tool(value=other())]",
            "[Tool(**args)]",
            "[a.b()]",
            "[Tool(3)]",
            "[A(),B()]",
        ):
            with self.assertRaises(ValueError):
                sources.api_row({"expected_output": "API-Request: " + request})

    def test_all_policies_and_no_label_side_channel(self):
        count = 0
        for task in suite.CATALOG.values():
            with self.assertRaises(ValueError):
                task.validate(dict(task.starter, source="override"))
            with self.assertRaises(ValueError):
                task.validate(dict(task.starter, tools="custom code"))
            for key in chain.from_iterable(self.panel.examples(task).values()):
                row = self.panel.episodes[key]
                for prompt, rule in product(
                    task.variants["prompt"], task.variants["tools"]
                ):
                    candidate = {"prompt": prompt, "tools": rule}
                    trace = self.panel.execute(task, key, candidate)
                    used = [r["prompt"] for r in trace["calls"]]
                    self.assertTrue(1 <= len(used) <= 3)
                    self.assertEqual(len(used), len(set(used)))
                    self.assertIn(scoring.score(row, trace["output"]), (0, 1))
                    if candidate == task.starter:
                        with patch.dict(row, target="secret"):
                            self.assertEqual(
                                self.panel.execute(task, key, candidate), trace
                            )
                    count += 1
        self.assertEqual(count, 4584)

    def test_response_errors_and_bounded_retry(self):
        task = suite.CATALOG["bfcl-relevance"]
        row = next(
            r for r in self.rows if r["task"] == task.id and r["target"] == "decline"
        )
        malformed = packets.unpack(row, 1, [1, 3, []])
        inputs = [malformed, (1, "decline"), (3, "call")]
        direct = policies.execute(task, row["tools"], inputs, task.starter)
        self.assertEqual(scoring.score(row, direct["output"]), 0)
        retried = policies.execute(
            task, row["tools"], inputs, dict(task.starter, tools=policies.RETRY)
        )
        self.assertEqual(scoring.score(row, retried["output"]), 1)
        self.assertEqual(len(retried["calls"]), 2)
        session = policies.Session(row["tools"], inputs, 1)
        for _ in range(3):
            session.ask()
        with self.assertRaises(ValueError):
            session.ask()

    def test_headroom_uses_only_dev(self):
        class DevOnly(suite.Suite):
            def feedback(self, task):
                evaluate = super().feedback(task)

                def checked(key, candidate):
                    if key not in self.examples(task)["dev"]:
                        raise AssertionError("Expected only development examples")
                    return evaluate(key, candidate)

                return checked

        summary = list(suite.headroom(DevOnly()))
        self.assertEqual(
            [name for name, _, start, best, _ in summary if best > start],
            ["when2call-clarify"],
        )

    def test_trace_is_detached_from_cache(self):
        task = suite.CATALOG["bfcl-router"]
        evaluate = self.panel.feedback(task)
        key = self.panel.examples(task)["train"][0]
        _, trace = evaluate(key, task.starter)
        before = json.dumps(trace)
        trace["calls"][0]["proposal"].clear()
        self.assertEqual(json.dumps(evaluate(key, task.starter)[1]), before)

    def test_locked_public_results(self):
        scores = suite.replay()
        table, macro = report.aggregate(scores)
        self.assertEqual(set(table), set(suite.CATALOG))
        self.assertEqual(
            {k: round(v * 100, 2) for k, v in macro.items()},
            {"starter": 90.49, "gepa": 89.25, "harness2": 90.49},
        )
        plan, traces = experiment.frozen(self.panel, suite.RESULTS)
        self.assertEqual(sum(map(len, plan["runs"].values())), 36)
        self.assertEqual(len(experiment.test_keys(traces)), 94)
        plan["inputs"] = "different"
        with self.assertRaisesRegex(ValueError, "inputs changed"):
            experiment.decisions(self.panel, plan)


class Matching(unittest.TestCase):
    def setUp(self):
        self.row = {
            "tools": [
                {
                    "name": "foo",
                    "parameters": {
                        "properties": {
                            "x": {"type": "integer"},
                            "y": {"type": "integer"},
                        },
                        "required": ["x"],
                    },
                }
            ],
            "target": [{"foo": {"x": [1, 2], "y": ["", 3]}}],
        }

    def test_optional_required_and_types(self):
        for args in ({"x": 1}, {"x": 2, "y": 3}):
            self.assertEqual(scoring.score(self.row, [[1, args]]), 1)
        for args in ({}, {"x": True}, {"x": "1"}, {"x": 1, "y": ""}, {"x": 1, "z": 3}):
            self.assertEqual(scoring.score(self.row, [[1, args]]), 0)
        for bad in (None, [], [1], [{}], [[0, {"x": 1}]], [[True, {"x": 1}]]):
            self.assertEqual(scoring.score(self.row, bad), 0)

    def test_multiset_not_greedy_order_or_reuse(self):
        self.row["target"].append({"foo": {"x": [1]}})
        a, b = [1, {"x": 1}], [1, {"x": 2}]
        self.assertEqual(scoring.score(self.row, [a, b]), 1)
        self.assertEqual(scoring.score(self.row, [b, a]), 1)
        self.assertEqual(scoring.score(self.row, [a, a]), 1)
        for bad in ([a], [b, b], [a, b, b]):
            self.assertEqual(scoring.score(self.row, bad), 0)

    def test_nested_alternatives_and_list_order(self):
        self.assertTrue(scoring._equal({"min": 2}, {"min": [1, 2]}))
        self.assertFalse(scoring._equal({"min": 2, "max": 3}, {"min": [1, 2]}))
        self.assertTrue(
            scoring._equal(["New York", "Los Angeles"], ["new  york", "LOS ANGELES"])
        )
        self.assertFalse(scoring._equal([2, 1], [1, 2]))
        self.assertFalse(scoring._equal(True, 1.0))
