"""Coverage and information boundaries for the hard OSS comparison."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from itertools import product
from pathlib import Path
from unittest.mock import patch

from benchmark.harness.data import digest
from benchmark.harnesses import experiment, report
from benchmark.harnesses.__main__ import main
from benchmark.harnesses.oss import packets, sources
from benchmark.harnesses.oss import suite as standard
from benchmark.harnesses.oss.hard import contracts, judge, protocol, suite
from benchmark.harnesses.oss.hard import report as diagnostics


class HardHarnesses(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = packets.cases()
        cls.panel = suite.Suite()

    def test_paired_inputs_and_partitions(self):
        self.assertEqual(self.panel.model, "gpt-6-luna (low)")
        self.assertEqual(self.panel.catalog.keys(), standard.CATALOG.keys())
        self.assertEqual(len(self.panel.episodes), 240)
        self.assertEqual(sum(map(len, self.panel.answers.values())), 720)
        masked = [dict(r, target="SECRET", source="SECRET") for r in self.rows]
        self.assertEqual(dict(protocol.texts(masked)), dict(protocol.texts(self.rows)))
        for control in (True, False):
            groups = {"fit": set(), "test": set()}
            for group, task, batch in protocol.batches(self.rows, control):
                self.assertTrue(1 <= len(batch) <= protocol.BATCH)
                for item in batch:
                    n = item[0]
                    row = self.rows[n - 1]
                    self.assertNotIn(n, groups[group])
                    groups[group].add(n)
                    self.assertIn(row["split"], protocol.GROUPS[group])
                    self.assertEqual(item[2:4], [row["question"], row["tools"]])
                    if not control:
                        self.assertEqual(task, row["task"])
                        self.assertEqual(
                            item[4], protocol.gateway(dict(row, split="SECRET"))
                        )
            self.assertEqual(len(groups["fit"]), 146)
            self.assertEqual(len(groups["test"]), 94)
            self.assertTrue(groups["fit"].isdisjoint(groups["test"]))
        with self.assertRaisesRegex(ValueError, "protocol changed"):
            suite.study(masked)

    def test_response_collection_and_locks(self):
        record = json.loads(protocol.CACHE.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for i, answers in enumerate(record["replies"]):
                folder = root / f"p{i}"
                folder.mkdir()
                for group in protocol.GROUPS:
                    numbers = [
                        x[0]
                        for g, _, batch in protocol.batches(self.rows)
                        if g == group
                        for x in batch
                    ]
                    (folder / f"{group}.jsonl").write_text(
                        sources.encode([answers[n - 1] for n in numbers]),
                        encoding="utf-8",
                    )
            out = root / "test.json"
            protocol.collect(root, out, "fixture", "test")
            other = suite.Suite(out)
            self.assertEqual(other.answers, self.panel.answers)
            with self.assertRaisesRegex(ValueError, "inputs changed"):
                experiment.frozen(other, suite.RESULTS)
            (root / "p0/test.jsonl").write_text("", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "coverage"):
                protocol.collect(root, out, "fixture", "test")
        with self.assertRaisesRegex(ValueError, "blind packets"):
            protocol.validate(self.rows, dict(record, inputs={}))
        record["replies"][1].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            protocol.validate(self.rows, record)

    def test_exhaust_search_space_and_enforce_call_limit(self):
        total = 0
        for task in suite.CATALOG.values():
            evaluate = self.panel.feedback(task)
            parts = self.panel.examples(task)
            with self.assertRaises(ValueError):
                task.validate(dict(task.starter, extra="answer"))
            with self.assertRaises(ValueError):
                task.validate(dict(task.starter, tools="use two helpers"))
            for key in parts["test"]:
                with self.assertRaisesRegex(ValueError, "train/development"):
                    evaluate(key, task.starter)
            for key in parts["train"] + parts["dev"] + parts["test"]:
                row = self.panel.episodes[key]
                for prompt, tools in product(
                    task.variants["prompt"], task.variants["tools"]
                ):
                    candidate = {"prompt": prompt, "tools": tools}
                    trace = self.panel.execute(task, key, candidate)
                    with patch.dict(row, target="SECRET", split="SECRET"):
                        self.assertEqual(
                            self.panel.execute(task, key, candidate), trace
                        )
                    calls = trace["calls"]
                    self.assertIn(len(calls), (1, 2))
                    self.assertEqual(
                        calls[0].keys(), {"confidence", "prompt", "decision", "plan"}
                    )
                    self.assertEqual(trace["output"]["decision"], calls[0]["decision"])
                    if len(calls) == 2:
                        self.assertEqual(calls[1].keys(), {"helper", "result"})
                        self.assertLessEqual(
                            sum(
                                a != b
                                for a, b in zip(
                                    calls[0]["plan"],
                                    trace["output"]["plan"],
                                    strict=True,
                                )
                            ),
                            1,
                        )
                    self.assertIn(self.panel.score({key: trace})[key], (0, 1))
                    total += 1
        self.assertEqual(total, 3600)

    def test_joint_grading(self):
        row = next(
            r
            for r in self.rows
            if r["task"] == "bfcl-relevance" and r["target"] == "decline"
        )
        state = protocol.gateway(row)
        plan = contracts.expected(row["task"], state, row["target"])

        def grade(decision, proposal):
            return judge.grade(
                row, state, {"output": {"decision": decision, "plan": proposal}}
            )

        self.assertEqual(grade("decline", plan), {"semantic": 1, "joint": 1})
        self.assertEqual(grade("call", plan), {"semantic": 0, "joint": 0})
        for proposal in (
            None,
            [],
            [None, plan[1]],
            [plan[0], plan[1] + 1],
            [plan[0], float(plan[1])],
        ):
            self.assertEqual(grade("decline", proposal), {"semantic": 1, "joint": 0})

    def test_format_check_leaves_primary_outputs_unchanged(self):
        trace = {"decision": "ask", "plan": [[2], 14]}
        self.assertEqual(diagnostics.accept_desk_array(trace)["plan"], [2, 14])
        self.assertEqual(trace["plan"], [[2], 14])
        wrapped = {"decision": [], "plan": [[6, 4]]}
        self.assertEqual(diagnostics.accept_wrapped_plan(wrapped)["plan"], [6, 4])
        self.assertEqual(wrapped["plan"], [[6, 4]])
        self.assertIs(diagnostics.accept_wrapped_plan(trace), trace)
        for proposal in (None, [2, 14], [[True], 14], [[2, 1], 14], [[2], 14, 0]):
            output = dict(trace, plan=proposal)
            self.assertIs(diagnostics.accept_desk_array(output), output)

    def test_cli_difficulty(self):
        def show(*args):
            argv = ["harnesses", "show", "--task", "bfcl-parallel", *args]
            with patch("sys.argv", argv), redirect_stdout(StringIO()) as output:
                main()
            return json.loads(output.getvalue())

        current = show()
        self.assertEqual(current, show("--difficulty", "hard"))
        self.assertEqual(current["model_call_limit"], 1)
        self.assertEqual(current["helper_limit"], 1)
        self.assertIn("gateway_rule", current)
        original = show("--difficulty", "standard")
        self.assertEqual(original["model_call_limit"], 3)
        self.assertNotIn("gateway_rule", original)
        self.assertEqual(original["examples"], current["examples"])

    def test_replay_and_headroom(self):
        # Independent run with only the 146 fit rows in the response cache.
        plan, traces = experiment.frozen(self.panel, suite.RESULTS)
        self.assertEqual(
            digest(plan["runs"]),
            "d616be1b6fb841cdd2b7b8a96603989b6d7c9def2260f58b71404509cf5bf6ad",
        )
        scores = suite.replay(suite=self.panel)
        _, macro = report.aggregate(scores)
        self.assertEqual(macro.keys(), {"starter", "gepa", "harness2"})
        self.assertEqual(
            {k: round(100 * v, 2) for k, v in macro.items()},
            {"starter": 67.29, "gepa": 53.82, "harness2": 61.65},
        )
        dev = list(standard.headroom(self.panel))
        self.assertEqual(len(dev), 6)
        self.assertTrue(all(best > start for _, _, start, best, _ in dev))
        self.assertEqual(sum(best - start for _, _, start, best, _ in dev), 22)
        self.assertEqual(sum(len(r["starter"]) for r in scores.values()), 94)
        self.assertEqual(len(list(diagnostics.pairs(scores))), 94)
        before = digest(traces)
        checks = diagnostics.sensitivity(self.panel, traces)
        self.assertEqual(digest(traces), before)
        self.assertEqual(
            {k: round(100 * v, 2) for k, v in checks["both"].items()},
            {"starter": 73.77, "gepa": 72.34, "harness2": 73.38},
        )
        self.assertIn("83.94", diagnostics.render())
