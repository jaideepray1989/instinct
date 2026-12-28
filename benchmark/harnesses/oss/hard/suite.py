"""Run hard and standard harnesses against the same partitioned source rows."""

import json
from pathlib import Path

from benchmark.harness.data import digest

from ... import experiment as exp
from .. import packets
from .. import suite as standard
from . import decoding, judge, protocol
from .tasks import CATALOG, execute

RESULTS = protocol.ROOT / "results"


def study(rows):
    """Check the public inputs, response decoder, policies and budgets."""
    spec = json.loads((protocol.ROOT / "study.json").read_text(encoding="utf-8"))
    if spec != {
        "protocol": protocol.metadata(rows),
        "decoder": decoding.VERSION,
        "control": protocol.metadata(rows, True),
        "source": digest(rows),
        "catalog": digest([task.describe() for task in CATALOG.values()]),
        "model": "gpt-6-luna",
        "effort": "low",
        "budget": exp.BUDGET,
        "seeds": list(exp.SEEDS),
        "metric": "Exact source decision and two gateway fields",
        "methods": list(exp.METHODS),
    }:
        raise ValueError("Hard study protocol changed")
    return spec


def load(rows, spec, path, control=False):
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    answers = protocol.validate(rows, record, control)
    if Path(path).resolve() in (
        protocol.CACHE.resolve(),
        protocol.CONTROL.resolve(),
    ) and any(record[k] != spec[k] for k in ("model", "effort")):
        raise ValueError("Unexpected published model or reasoning effort")
    return record, answers


def _feedback(task, inputs):
    def evaluate(key, candidate):
        if key not in inputs:
            raise ValueError("Episode outside train/development")
        row, state, answers = inputs[key]
        trace = execute(task, state, answers, candidate)
        return judge.grade(row, state, trace)["joint"], trace

    return evaluate


class Suite(standard.Suite):
    catalog = CATALOG

    def __init__(self, cache=protocol.CACHE):
        rows = packets.cases()
        standard.validate(rows)
        spec = study(rows)
        self.episodes = {r["source"]: r for r in rows}
        self.states = {k: protocol.gateway(r) for k, r in self.episodes.items()}
        record, self.answers = load(rows, spec, cache)
        # Inspection only. Policies and their feedback receive decoded answers.
        self.raw_replies = dict(
            zip(self.episodes, zip(*record["replies"], strict=True), strict=True)
        )
        self.model = f"{record['model']} ({record['effort']})"
        # Lock both the raw responses and exactly what the optimizer sees.
        self.inputs = digest([spec, record, self.answers])

    def feedback(self, task):
        parts = self.examples(task)
        return _feedback(
            task,
            {
                k: (self.episodes[k], self.states[k], self.answers[k])
                for k in parts["train"] + parts["dev"]
            },
        )

    def execute(self, task, key, candidate):
        if self.episodes[key]["task"] != task.id:
            raise ValueError("Wrong hard harness")
        return execute(task, self.states[key], self.answers[key], candidate)

    def score(self, traces):
        return {
            k: judge.grade(self.episodes[k], self.states[k], trace)["joint"]
            for k, trace in traces.items()
        }


def replay(folder=RESULTS, suite=None):
    return standard.replay(folder, suite or Suite(), published=RESULTS)
