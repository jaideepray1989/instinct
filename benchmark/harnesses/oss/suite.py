"""Harness optimization on a fixed, paired tool-use panel."""

import json
import re
from itertools import product
from pathlib import Path

from benchmark.harness.data import digest

from .. import experiment as exp
from . import packets, scoring
from .policies import CATALOG, execute
from .sources import ROOT

RESULTS = ROOT / "results"


def validate(rows):
    seen = set()
    totals = {
        task: {split: 0 for split in ("train", "dev", "test")} for task in CATALOG
    }
    for row in rows:
        task = row["task"]
        key = row["source"]
        text = re.sub(r"\W", "", row["question"].casefold())
        if not text or text in seen or key in seen:
            raise ValueError(f"Duplicate or empty example {key}")
        seen.update((text, key))
        totals[task][row["split"]] += 1
        tools = row["tools"]
        schemas = {t["name"]: t["parameters"] for t in tools}
        if not tools or len(schemas) != len(tools):
            raise ValueError(f"Invalid tool menu {key}")
        target = row["target"]
        mode = packets.MODES[task]
        if mode in ("gate", "triage"):
            valid = (
                {"call", "decline"} if mode == "gate" else {"call", "decline", "ask"}
            )
            if target not in valid:
                raise ValueError(f"Invalid routing target {key}")
            continue
        if not isinstance(target, list) or not (
            2 <= len(target) <= 4 if mode == "batch" else len(target) == 1
        ):
            raise ValueError(f"Wrong number of expected calls {key}")
        for call in target:
            if len(call) != 1:
                raise ValueError("Expected one tool per reference call")
            name, params = next(iter(call.items()))
            schema = schemas[name]
            if not set(schema.get("required", [])) <= params.keys() <= schema[
                "properties"
            ].keys() or any(not isinstance(v, list) or not v for v in params.values()):
                raise ValueError(f"Invalid reference arguments for {key}")
    if any(min(c.values()) < 2 for c in totals.values()):
        raise ValueError("Missing task partition")


def _feedback(task, rows, answers):
    def evaluate(key, candidate):
        if key not in rows:
            raise ValueError("Episode outside train/development")
        trace = execute(task, rows[key]["tools"], answers[key], candidate)
        return scoring.score(rows[key], trace["output"]), trace

    return evaluate


class Suite:
    catalog = CATALOG

    def __init__(self, cache=packets.CACHE):
        rows = packets.cases()
        validate(rows)
        self.episodes = {r["source"]: r for r in rows}
        record = json.loads(Path(cache).read_text(encoding="utf-8"))
        self.answers = packets.responses(rows, record)
        self.model = record["meta"]["model"]
        self.inputs = digest([rows, record])

    def examples(self, task):
        return {
            split: [
                key
                for key, r in self.episodes.items()
                if r["task"] == task.id and r["split"] == split
            ]
            for split in ("train", "dev", "test")
        }

    def feedback(self, task):
        parts = self.examples(task)
        keys = parts["train"] + parts["dev"]
        return _feedback(
            task,
            {k: self.episodes[k] for k in keys},
            {k: self.answers[k] for k in keys},
        )

    def execute(self, task, key, candidate):
        row = self.episodes[key]
        if row["task"] != task.id:
            raise ValueError("Wrong tool-use harness")
        return execute(task, row["tools"], self.answers[key], candidate)

    def fingerprint(self, names):
        return digest([self.inputs, [self.catalog[name].describe() for name in names]])

    def score(self, traces):
        return {
            key: scoring.score(self.episodes[key], trace["output"])
            for key, trace in traces.items()
        }


def headroom(suite):
    """Diagnostic only. Exhaust the finite policy space on development examples."""
    for task in suite.catalog.values():
        keys = suite.examples(task)["dev"]
        evaluate = suite.feedback(task)
        patterns = set()
        for prompt, rule in product(task.variants["prompt"], task.variants["tools"]):
            artifact = {"prompt": prompt, "tools": rule}
            patterns.add(tuple(evaluate(k, artifact)[0] for k in keys))
        baseline = sum(evaluate(k, task.starter)[0] for k in keys)
        yield (
            task.id,
            len(keys),
            int(baseline),
            int(max(map(sum, patterns))),
            len(patterns),
        )


def replay(folder=RESULTS, suite=None, *, published=RESULTS):
    suite = suite or Suite()
    plan, traces = exp.frozen(suite, folder)
    if (
        Path(folder).resolve() == published.resolve()
        and plan["runs"].keys() != suite.catalog.keys()
    ):
        raise ValueError("Incomplete published tool-use benchmark")
    return {
        task: {label: suite.score(rows) for label, rows in group.items()}
        for task, group in traces.items()
    }
