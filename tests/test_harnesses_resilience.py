"""Validate event replay, isolation and the complete resilience experiment."""

import json
import tempfile
import unittest
from collections import Counter
from copy import deepcopy
from itertools import product
from pathlib import Path
from unittest.mock import patch

from benchmark.harness.data import digest
from benchmark.harnesses import experiment, report
from benchmark.harnesses.oss import scoring, sources
from benchmark.harnesses.oss import suite as standard
from benchmark.harnesses.oss.hard import contracts, helpers
from benchmark.harnesses.oss.hard import protocol as initial
from benchmark.harnesses.oss.hard import suite as hard
from benchmark.harnesses.oss.resilience import events, protocol, suite
from benchmark.harnesses.oss.resilience import report as diagnostics


class PublicUpdates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = hard.Suite()

    def test_revision_order_pending_and_repeated_fields(self):
        state = {"header": 3, "block": 8, "fields": {"x": [5, 4, 2]}}
        feed = [
            [14, "pending", 5, [8, 20, 8]],
            [12, "posted", 5, [9, 10, 4]],
            [11, "posted", "header", 7],
            [10, "posted", 5, [6, 10, 4]],
        ]
        after = events.apply("bfcl-arguments", state, feed)
        self.assertEqual(after, {"header": 7, "block": 8, "fields": {"x": [9, 10, 4]}})
        decision = [[1, {"x": 1}]]
        self.assertEqual(
            contracts.expected("bfcl-arguments", state, decision), [[5], 8]
        )
        self.assertEqual(
            contracts.expected("bfcl-arguments", after, decision), [[9], 24]
        )

    def test_every_state_changes_and_stays_feasible(self):
        for k, row in self.base.episodes.items():
            task = row["task"]
            state = self.base.states[k]
            changes = events.make(task, state)
            before = deepcopy((state, changes))
            after = events.apply(task, state, changes)
            self.assertEqual((state, changes), before)
            self.assertNotEqual(state, after)
            self.assertEqual(changes, events.make(task, deepcopy(state)))
            self.assertNotEqual(changes, sorted(changes))
            self.assertEqual(after, events.apply(task, state, changes[::-1]))
            posted = [v for v in changes if v[1] == "posted"]
            self.assertEqual(len(posted), len(changes) - 1)
            self.assertEqual(len({x[2] for x in posted}), len(posted) - 1)
            self.assertEqual(after, events.apply(task, state, posted))
            if task == "bfcl-router":
                zones = {
                    z
                    for z, _, _, _, ms, q in after["providers"]
                    if ms + q <= after["limit"]
                }
                self.assertGreaterEqual(len(zones), 2)
            if task == "when2call-clarify":
                self.assertTrue(
                    all(start + q < stop for _, start, stop, q in after["desks"])
                )
            if task == "api-bank-dialogue":
                self.assertGreater(after["deadline_ms"], after["elapsed_ms"])
            for _, decision, _ in self.base.answers[k]:
                if not scoring.score(row, decision):
                    continue
                target = contracts.expected(task, after, decision)
                first = helpers.assist(task, after, decision, [None, None], 0)
                self.assertEqual(first, [target[0], None])
                self.assertEqual(
                    helpers.assist(task, after, decision, first, 1), target
                )

    def test_both_stages_required_for_credit(self):
        row = {"task": "when2call-clarify", "target": "ask"}
        states = [{"now": 300, "desks": [["ask", 250, 400, n]]} for n in (5, 15)]

        def grade(a, b, decision="ask"):
            return suite.grade(
                row, states, {"output": {"decision": decision, "plans": [a, b]}}
            )

        correct = grade([1, 5], [1, 15])
        self.assertEqual(
            correct, {"decision": 1, "initial": 1, "updated": 1, "joint": 1}
        )
        self.assertEqual(
            grade([1, 5], [1, 5]),
            {"decision": 1, "initial": 1, "updated": 0, "joint": 0},
        )
        self.assertEqual(grade([1, 15], [1, 15])["joint"], 0)
        self.assertEqual(grade([1, 5], [True, 15])["joint"], 0)
        self.assertFalse(any(grade([1, 5], [1, 15], "decline").values()))

    def test_blind_followups_and_coverage(self):
        base = self.base
        original = dict(protocol.texts(base))
        self.assertEqual(len(original), 84)
        masked = {k: dict(r, target="HIDDEN") for k, r in base.episodes.items()}
        with patch.object(base, "episodes", masked):
            self.assertEqual(dict(protocol.texts(base)), original)
        counts = Counter()
        rows = list(base.episodes.values())
        seen = set()
        for prompt, group, _, task, batch in protocol.batches(base):
            for n, work, state, feed in batch:
                row = rows[n - 1]
                self.assertNotIn((prompt, n), seen)
                seen.add((prompt, n))
                counts[group] += 1
                self.assertIn(row["split"], initial.GROUPS[group])
                self.assertEqual(task, row["task"])
                key = row["source"]
                self.assertEqual(
                    work, protocol.workload(task, base.answers[key][prompt][1])
                )
                self.assertEqual(state, base.states[key])
                self.assertEqual(feed, events.make(task, state))
        self.assertEqual(counts, {"fit": 438, "test": 282})
        self.assertEqual(
            json.loads(suite.STUDY.read_text(encoding="utf-8")),
            suite.specification(base),
        )

    def test_followup_normalization_does_not_guess(self):
        parse = protocol.parse
        for raw in ([1, 3, 2, 5], [1, 3, [2, 5]], [1, 3, [[2, 5]]], [1, 3, [2], 5]):
            self.assertEqual(parse("bfcl-router", 1, raw), (3, [2, 5]))
        self.assertEqual(parse("bfcl-arguments", 1, [1, 2, [2], 5]), (2, [[2], 5]))
        self.assertEqual(
            parse("when2call-clarify", 1, [1, 2, [2, 4], 5]), (2, [[2, 4], 5])
        )
        for reply in ([1, True, 1, 5], [1, 4, 2, 3], [2, 3, 1, 5], [True, 2, 1, 3], []):
            with self.assertRaises(ValueError):
                parse("bfcl-router", 1, reply)


class ResilienceExperiment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = suite.Suite()
        cls.base = hard.Suite()

    def test_responses_round_trip_and_mismatch_rejection(self):
        record = json.loads(protocol.CACHE.read_text(encoding="utf-8"))
        self.assertEqual(sum(map(len, record["replies"])), 720)
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            groups = {}
            for i, group, _, _, batch in protocol.batches(self.base):
                groups.setdefault((i, group), []).extend(
                    record["replies"][i][r[0] - 1] for r in batch
                )
            for (i, group), values in groups.items():
                folder = root / f"p{i}"
                folder.mkdir(exist_ok=True)
                (folder / f"{group}.jsonl").write_text(
                    sources.encode(values), encoding="utf-8"
                )
            out = root / "copy.json"
            protocol.collect(self.base, root, out, record["model"], record["effort"])
            self.assertEqual(json.loads(out.read_text(encoding="utf-8")), record)
            copy = suite.Suite(out, initial_cache=initial.CACHE)
            self.assertEqual(copy.inputs, self.panel.inputs)
            (root / "p1/test.jsonl").write_text("", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "coverage"):
                protocol.collect(self.base, root, out, "unused", "low")
            raw = json.loads(initial.CACHE.read_text(encoding="utf-8"))
            raw["model"] = "different"
            alt = root / "different.json"
            alt.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "initial responses"):
                suite.Suite(out, initial_cache=alt)
            record["replies"][0][0][1] = 1 if record["replies"][0][0][1] != 1 else 2
            out.write_text(json.dumps(record), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "inputs changed"):
                experiment.frozen(suite.Suite(out), suite.RESULTS)
        record["replies"][1].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            protocol.validate(self.base, record)

    def test_all_policies_and_holdout_isolation(self):
        count = 0
        for task in self.panel.catalog.values():
            parts = self.panel.examples(task)
            self.assertEqual(parts, self.base.examples(task))
            evaluate = self.panel.feedback(task)
            for k in parts["test"]:
                with self.assertRaisesRegex(ValueError, "outside train"):
                    evaluate(k, task.starter)
            for k in parts["train"] + parts["dev"] + parts["test"]:
                row = self.panel.episodes[k]
                for prompt, tools in product(
                    task.variants["prompt"], task.variants["tools"]
                ):
                    candidate = {"prompt": prompt, "tools": tools}
                    trace = self.panel.execute(task, k, candidate)
                    self.assertIn(len(trace["calls"]), (2, 3))
                    self.assertEqual(
                        trace["output"]["decision"], trace["calls"][0]["decision"]
                    )
                    self.assertIn(self.panel.score({k: trace})[k], (0, 1))
                    with patch.dict(row, target=None, split="SECRET"):
                        self.assertEqual(self.panel.execute(task, k, candidate), trace)
                    count += 1
        self.assertEqual(count, 7200)

    def test_worked_example_needs_the_right_prompt_and_phase(self):
        task = self.panel.catalog["bfcl-parallel"]
        key = "parallel_multiple_133"
        self.assertIn(key, self.panel.examples(task)["train"])
        evaluate = self.panel.feedback(task)
        for prompt, tools in product(task.variants["prompt"], task.variants["tools"]):
            score, trace = evaluate(key, {"prompt": prompt, "tools": tools})
            if prompt == task.starter["prompt"]:
                self.assertEqual(score, 0)
            if (
                prompt == task.variants["prompt"][2]
                and tools == task.variants["tools"][1]
            ):
                self.assertEqual(score, 1)
                self.assertEqual(trace["output"]["plans"], [[[3, 1], 27], [[3, 2], 30]])

    def test_frozen_study(self):
        plan, traces = experiment.frozen(self.panel, suite.RESULTS)
        # Fit independently with only the 438 follow-up replies from train and dev.
        self.assertEqual(
            digest(plan["runs"]),
            "259ccf23396c1b9f8c47b29e7e16c510310f63d8715fefff1568fb6dc29bc50d",
        )
        self.assertEqual(len(experiment.test_keys(traces)), 94)
        scores = suite.replay(suite=self.panel)
        _, macro = report.aggregate(scores)
        self.assertEqual(
            {key: round(100 * value, 2) for key, value in macro.items()},
            {"starter": 40.76, "gepa": 46.52, "harness2": 52.71},
        )
        hard_scores = hard.replay(suite=self.base)
        _, previous = report.aggregate(hard_scores)
        self.assertLess(macro["starter"], previous["starter"])
        dev = list(standard.headroom(self.panel))
        self.assertEqual(len(dev), 6)
        self.assertTrue(all(best > start for _, _, start, best, _ in dev))
        self.assertEqual(sum(best - start for _, _, start, best, _ in dev), 17)
        detail = diagnostics.components(self.panel, traces)
        self.assertEqual(diagnostics.extract(detail, "joint"), scores)
        reservations = diagnostics.extract(detail, "initial")
        transfer = diagnostics.transfer(self.panel)
        for name, group in scores.items():
            self.assertEqual(
                reservations[name]["starter"], hard_scores[name]["starter"]
            )
            self.assertEqual(transfer[name]["starter"], group["starter"])
            for label in group:
                for key in group[label]:
                    self.assertLessEqual(
                        group[label][key], reservations[name][label][key]
                    )
                    self.assertLessEqual(
                        transfer[name][label][key], hard_scores[name][label][key]
                    )
        clean, changed, total, invalid = diagnostics.checks(
            self.panel, experiment.test_keys(traces)
        )
        self.assertEqual((len(clean), invalid), (93, 0))
        self.assertEqual((changed, total), (79, 81))
        self.assertEqual(sum(map(len, plan["runs"].values())), 36)
