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

    def test_format_audit_and_remaining_ambiguities(self):
        self.assertEqual(
            diagnostics.format_audit(self.panel),
            {
                "repaired": 129,
                "wrapped first field": 97,
                "wrapped pair": 20,
                "redundant call": 12,
                "unresolved": 29,
            },
        )
        raw = json.loads(protocol.CACHE.read_text(encoding="utf-8"))
        before = digest(raw)
        self.assertEqual(protocol.validate(self.rows, raw), self.panel.answers)
        self.assertEqual(digest(raw), before)
        # The previous fit must never replay silently against the new decoder.
        with self.assertRaisesRegex(ValueError, "Expected the published hard plan"):
            diagnostics.previous_policies(self.panel, {}, suite.RESULTS / "plan.json")

    def test_public_baseline_alias(self):
        def export(*args):
            argv = [
                "harnesses",
                "export",
                "--difficulty",
                "hard",
                "--task",
                "bfcl-parallel",
                *args,
            ]
            with patch("sys.argv", argv), redirect_stdout(StringIO()) as output:
                main()
            return json.loads(output.getvalue())

        self.assertEqual(export(), suite.CATALOG["bfcl-parallel"].starter)
        self.assertEqual(
            export("--method", "unoptimized"), export("--method", "starter")
        )

    def test_inspect_shows_raw_and_decoded_response(self):
        argv = [
            "harnesses",
            "inspect",
            "--difficulty",
            "hard",
            "--task",
            "bfcl-router",
            "--episode",
            "multiple_31",
            "--seed",
            "17",
        ]
        with patch("sys.argv", argv), redirect_stdout(StringIO()) as output:
            main()
        text = output.getvalue()
        self.assertIn("Unoptimized", text)
        self.assertIn("Normalized wrapped pair", text)
        self.assertIn("[[3, 5]]", text)
        self.assertIn('"plan": [3, 5]', text)

    def test_cli_difficulty(self):
        def show(*args):
            argv = ["harnesses", "show", "--task", "bfcl-parallel", *args]
            with patch("sys.argv", argv), redirect_stdout(StringIO()) as output:
                main()
            return json.loads(output.getvalue())

        current = show("--difficulty", "hard")
        default = show()
        self.assertEqual(default, show("--difficulty", "resilience"))
        self.assertEqual(default["model_call_limit"], 2)
        self.assertEqual(default["helper_limit"], 1)
        self.assertEqual(default["examples"], current["examples"])
        self.assertEqual(current["unoptimized"], suite.CATALOG["bfcl-parallel"].starter)
        self.assertNotIn("starter", current)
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
            "5ad4f90af0ed110420676684963af7030f1035266e3dcba8281af9c2b3351a71",
        )
        scores = suite.replay(suite=self.panel)
        _, macro = report.aggregate(scores)
        self.assertEqual(macro.keys(), {"starter", "gepa", "harness2"})
        self.assertEqual(
            {k: round(100 * v, 2) for k, v in macro.items()},
            {"starter": 73.77, "gepa": 74.04, "harness2": 76.31},
        )
        dev = list(standard.headroom(self.panel))
        self.assertEqual(len(dev), 6)
        self.assertTrue(all(best > start for _, _, start, best, _ in dev))
        self.assertEqual(sum(best - start for _, _, start, best, _ in dev), 14)
        self.assertEqual(sum(len(r["starter"]) for r in scores.values()), 94)
        self.assertEqual(len(list(diagnostics.pairs(scores))), 94)
        before = digest(traces)
        count, checks = diagnostics.sensitivity(self.panel, traces)
        self.assertEqual(count, 93)
        self.assertEqual(digest(traces), before)
        self.assertEqual(
            {k: round(100 * v, 2) for k, v in checks["clean"].items()},
            {"starter": 74.15, "gepa": 73.84, "harness2": 76.51},
        )
        self.assertEqual(
            {k: round(100 * v, 2) for k, v in checks["prompt"].items()},
            {"starter": 73.77, "gepa": 69.80, "harness2": 65.01},
        )
        output = diagnostics.render()
        self.assertIn("83.94", output)
        self.assertIn("Unoptimized", output)
        self.assertNotIn("starter", output.lower())
