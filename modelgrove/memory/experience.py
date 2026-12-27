"""Retrieve paired validation evidence for open-ended architecture decisions."""

from collections import Counter, defaultdict
from statistics import mean

from ..search import BM25
from .analysis import groups
from .records import number, text


def paired_outcome(gains, minimum, *, expected, distinct_seeds):
    """Classify a direction-adjusted batch without letting partial fits vote."""
    if distinct_seeds < 2 or len(gains) != expected or distinct_seeds != expected:
        return "incomplete"
    if min(gains) > 0 and mean(gains) >= minimum:
        return "win"
    if max(gains) < 0:
        return "regression"
    return "mixed"


def _comparison(pairs):
    """One vote per measured change. Never infer a regression from a crash."""
    trial, base = pairs[0]
    if base is None:
        return None
    minimum = trial.config.get("minimum", 0)
    if not number(minimum) or minimum < 0:
        raise ValueError("The minimum practical gain must be finite and nonnegative")
    gains = []
    for candidate, reference in pairs:
        if candidate.status != "completed":
            continue
        sign = 1 if candidate.direction == "max" else -1
        gains.append(sign * (candidate.score - reference.score))
    seeds = {row.seed for row, _ in pairs}
    outcome = paired_outcome(
        gains, minimum, expected=len(pairs), distinct_seeds=len(seeds)
    )
    return {
        "dataset": trial.dataset,
        "metric": trial.metric,
        "hypothesis": trial.hypothesis,
        "reference": base.hypothesis,
        "patterns": sorted(trial.patterns),
        "minimum": minimum,
        "outcome": outcome,
        "gains": gains,
        "ids": [row.id for row, _ in pairs],
        "baselines": [row.baseline for row, _ in pairs],
    }


def _support(examples):
    """Average within donor first. Two neutral pseudo-tasks shrink sparse signals."""
    votes = defaultdict(lambda: defaultdict(list))
    for item in examples:
        value = {"win": 1, "regression": -1, "mixed": 0}[item["outcome"]]
        for pattern in item["patterns"]:
            votes[pattern][item["dataset"]].append(value)
    result = {}
    for tag, by_task in sorted(votes.items()):
        values = [mean(v) for v in by_task.values()]
        result[tag] = {
            "tasks": len(values),
            "positive": sum(v > 0 for v in values),
            "negative": sum(v < 0 for v in values),
            "support": round(sum(values) / (2 + len(values)), 6),
        }
    return result


def experience(memory, question, *, dataset, model, study, as_of=None):
    """Read one frozen study prefix. Use only other tasks in this model family."""
    if not all(text(v) for v in (question, dataset, model, study)):
        raise ValueError("Supply a question, target dataset, model family and study")
    snapshot = memory.snapshot() if as_of is None else as_of
    target = dataset.strip().casefold()
    counts = Counter()
    docs, items = {}, {}
    for pairs in groups(
        memory, study=study, model=model, as_of=snapshot, exclude_dataset=dataset
    ):
        trial = pairs[0][0]
        if any(
            name.strip().casefold() == target
            for name in [trial.dataset, *trial.exposure]
        ):
            continue
        item = _comparison(pairs)
        if item is None:
            continue
        counts[item["outcome"]] += 1
        if item["outcome"] == "incomplete":
            continue
        docs[trial.id] = " ".join(
            [
                trial.dataset,
                trial.hypothesis,
                *trial.patterns,
                str(trial.conditions.get("problem", "")),
            ]
        )
        items[trial.id] = item

    support = _support(items.values())
    relevance = BM25(docs).score(question) if docs else {}
    selected = []
    # Keep a counterexample even if positive evidence dominates retrieval.
    for outcome, sign in (("win", 1), ("regression", -1), ("mixed", 0)):
        if outcome == "mixed" and len(selected) == 2:
            break
        choices = []
        for key, item in items.items():
            if item["outcome"] != outcome:
                continue
            signals = [support[p]["support"] for p in item["patterns"]]
            score = relevance[key] + 0.25 * sign * (mean(signals) if signals else 0)
            choices.append((-score, key))
        if choices:
            _, key = min(choices)
            selected.append(dict(items[key], relevance=round(relevance[key], 6)))
    return {
        "study": study,
        "snapshot": snapshot,
        "dataset": dataset,
        "model": model,
        "counts": dict(counts),
        "support": support,
        "examples": selected,
    }
