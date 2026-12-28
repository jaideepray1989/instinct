"""A decision must work at reservation and dispatch, sharing one repair."""

import json
from pathlib import Path

from benchmark.harness.data import digest

from ... import experiment as exp
from .. import scoring
from .. import suite as standard
from ..hard import contracts
from ..hard import suite as hard
from . import events, protocol
from .tasks import CATALOG, execute

RESULTS = protocol.ROOT / "results"
STUDY = protocol.ROOT / "study.json"


def specification(base):
    return {
        "protocol": protocol.metadata(base),
        "catalog": digest([t.describe() for t in CATALOG.values()]),
        "budget": exp.BUDGET,
        "seeds": list(exp.SEEDS),
        "methods": list(exp.METHODS),
        "model": "gpt-6-luna",
        "effort": "low",
        "metric": "Exact decision, reservation plan and dispatch plan",
    }


def grade(row, states, trace):
    output = trace["output"]
    decision = output["decision"]
    correct = [0, 0]
    source = int(scoring.score(row, decision))
    if source and isinstance(output["plans"], list) and len(output["plans"]) == 2:
        for i, state in enumerate(states):
            expected = contracts.expected(row["task"], state, decision)
            correct[i] = int(digest(output["plans"][i]) == digest(expected))
    return {
        "decision": source,
        "initial": correct[0],
        "updated": correct[1],
        "joint": correct[0] * correct[1],
    }


def _feedback(task, inputs):
    def evaluate(key, candidate):
        if key not in inputs:
            raise ValueError("Episode outside train/development")
        row, states, answers = inputs[key]
        trace = execute(task, states, answers, candidate)
        return grade(row, states, trace)["joint"], trace

    return evaluate


class Suite(standard.Suite):
    catalog = CATALOG

    def __init__(self, cache=protocol.CACHE, *, initial_cache=None):
        base = hard.Suite()
        spec = json.loads(STUDY.read_text(encoding="utf-8"))
        if spec != specification(base):
            raise ValueError("Resilience protocol changed")
        if initial_cache is not None:
            # Never pair a new source decision with a different workload's plan.
            # protocol.validate binds every follow-up packet to this exact cache.
            base = hard.Suite(initial_cache)
        record = json.loads(Path(cache).read_text(encoding="utf-8"))
        if Path(cache).resolve() == protocol.CACHE.resolve() and any(
            record[k] != spec[k] for k in ("model", "effort")
        ):
            raise ValueError("Unexpected published model or reasoning effort")
        self.episodes = base.episodes
        self.states = {}
        self.updates = {}
        for key, row in self.episodes.items():
            state = base.states[key]
            changes = events.make(row["task"], state)
            self.updates[key] = changes
            self.states[key] = [state, events.apply(row["task"], state, changes)]
        self.answers = protocol.validate(base, record)
        self.raw_replies = base.raw_replies
        self.followups = dict(
            zip(self.episodes, zip(*record["replies"], strict=True), strict=True)
        )
        self.inputs = digest([spec, record, self.states, self.answers])
        second = f"{record['model']} ({record['effort']})"
        self.model = (
            base.model if base.model == second else f"{base.model} then {second}"
        )

    def feedback(self, task):
        parts = self.examples(task)
        return _feedback(
            task,
            {
                key: (self.episodes[key], self.states[key], self.answers[key])
                for key in parts["train"] + parts["dev"]
            },
        )

    def execute(self, task, key, candidate):
        if self.episodes[key]["task"] != task.id:
            raise ValueError("Wrong resilience harness")
        return execute(task, self.states[key], self.answers[key], candidate)

    def score(self, traces):
        return {
            k: grade(self.episodes[k], self.states[k], trace)["joint"]
            for k, trace in traces.items()
        }


def replay(folder=RESULTS, suite=None):
    return standard.replay(folder, suite or Suite(), published=RESULTS)
