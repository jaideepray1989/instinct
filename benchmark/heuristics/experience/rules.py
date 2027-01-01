"""Source-only conditional rules for the pilot. The memory has no target store."""

import itertools
from dataclasses import dataclass
from statistics import mean

from core.memory.mechanisms import checked_response

from ..catalog import ARMS, digest
from ..scoring import margin, sign


def delta(cue):
    return round(cue[1] - cue[0], 6)


def _samples(prior, metric, bit):
    mask = 4 >> bit
    for item in prior:
        scores = item["scores"]
        width = max(max(scores) - min(scores), margin(metric, scores[0]))
        changes = [
            100 * sign(metric) * (scores[a | mask] - scores[a]) / width
            for a in range(8)
            if not a & mask
        ]
        yield delta(item["cue"][bit]), changes


def _fit(rows):
    # Minimize squared error of the mean effect per population. No split may
    # reveal one individual source or use the distribution of target cues.
    def error(group):
        effects = [mean(changes) for _, changes in group]
        center = mean(effects)
        return sum((v - center) ** 2 for v in effects)

    xs = sorted({x for x, _ in rows})
    best, cut, leaves = error(rows), None, [rows]
    for a, b in itertools.pairwise(xs):
        threshold = round((a + b) / 2, 7)
        groups = [
            [r for r in rows if (r[0] > threshold) == flag] for flag in (False, True)
        ]
        if min(map(len, groups)) < 2:
            continue
        loss = sum(map(error, groups))
        if loss < best:
            best, cut, leaves = loss, threshold, groups
    return cut, leaves


def _branch(cut, x):
    return int(cut is not None and x > cut)


def _summarize(group):
    effects = [mean(changes) for _, changes in group]
    return {
        "sources": len(group),
        "on_wins": sum(v > 0 for v in effects),
        "gain": round(mean(effects), 2),
        "by_partner": [
            round(mean(values), 2)
            for values in zip(*(c for _, c in group), strict=True)
        ],
    }


def extract(prior, metric):
    """Compile once per stream. One source has one vote, despite its four contrasts."""
    if len(prior) != 8 or any(
        set(row) != {"cue", "scores"} or len(row["scores"]) != 8 or len(row["cue"]) != 3
        for row in prior
    ):
        raise ValueError("Supply eight public history rows only")
    rules = []
    for bit in range(3):
        rows = list(_samples(prior, metric, bit))
        cut, groups = _fit(rows)
        correct = 0
        for i, (x, y) in enumerate(rows):
            local, parts = _fit(rows[:i] + rows[i + 1 :])
            predicted = mean(mean(v) for _, v in parts[_branch(local, x)])
            correct += (predicted > 0) == (mean(y) > 0)
        rules.append(
            {
                "bit": bit + 1,
                "cut": cut,
                "loo": correct,
                "branches": [_summarize(g) for g in groups],
            }
        )
    return rules


def scope(row):
    return digest([row["family"], row["problem"], row["axes"], row["metric"]])


def _slot(arm, bit):
    return int(arm[:bit] + arm[bit + 1 :], 2)


@dataclass(frozen=True)
class _Read:
    snapshot: str
    scope: str
    plans: tuple
    cues: tuple
    bits: tuple


class RuleMemory:
    """Plan-aware recall and reflection over a frozen, source-derived rule set."""

    def __init__(self, library):
        self._library = library
        self._snapshot = digest(library)

    def recall(self, row, plans):
        if len(plans) != 2 or any(a not in ARMS for a in plans) or plans[0] == plans[1]:
            raise ValueError("Expected two distinct plans")
        lead, backup = plans
        key = scope(row)
        # Review disagreements first and look for shared blind spots second.
        bits = (
            tuple(sorted(range(3), key=lambda i: lead[i] == backup[i]))
            if key in self._library
            else ()
        )
        return _Read(
            self._snapshot, key, tuple(plans), tuple(map(delta, row["cue"])), bits
        )

    def reflect(self, read):
        if (
            not isinstance(read, _Read)
            or self._snapshot != read.snapshot
            or digest(self._library) != self._snapshot
        ):
            raise ValueError("Changed experimental memory")
        evidence = {}
        for i in read.bits:
            rule = self._library[read.scope][i]
            branch = rule["branches"][_branch(rule["cut"], read.cues[i])]
            effects = [branch["by_partner"][_slot(a, i)] for a in read.plans]
            evidence[f"bit-{i + 1}"] = {
                "bit": i + 1,
                "effect_on": effects,
                "against": branch["sources"] - branch["on_wins"]
                if branch["gain"] > 0
                else branch["on_wins"],
                "conflict": any(x * branch["gain"] < 0 for x in effects),
                "loo": rule["loo"],
                "sources": branch["sources"],
            }
        return checked_response(
            {
                "use": list(evidence),
                "answer": "Check the on versus off effect in each draft's partner context."
                if evidence
                else "No compatible mechanism.",
                "risk": "A reversed partner effect or low held-out source agreement weakens a rule.",
                "check": "Test one switch at a time, or repeat an unexpectedly weak leader.",
            },
            evidence,
        )
