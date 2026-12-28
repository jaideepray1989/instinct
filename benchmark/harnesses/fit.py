"""Fit one reusable harness per task. Only training and development IDs enter here."""

from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
from math import sqrt
from pathlib import Path
from random import Random
from statistics import mean
from tempfile import TemporaryDirectory
from threading import Lock

from benchmark.harness import evolution

_FIELDS = {"inv1": "prompt", "dom1": "tools"}


def _mutate(bank, current, score, trials):
    """Try unseen edits first, then balance paired train gains and exploration.

    A weaker parent gives less-tested edits a larger bonus. Each observation in
    trials is (variant index, gain over the same parent on one train episode).
    Ties follow the declared variant order.
    """
    gains = defaultdict(list)
    for index, gain in trials:
        gains[index].append(gain)

    def priority(index):
        values = gains[index]
        if not values:
            return float("inf")
        return mean(values) + (1 - score) / sqrt(len(values))

    return max((i for i, text in enumerate(bank) if text != current), key=priority)


def _gepa(train, dev, initial, evaluate, variants, budget, seed):
    # GEPA evaluates the proposed edit on the very same minibatch as its
    # parent. Pair only those observations. No dev scores enter the editor.
    history = defaultdict(list)
    pending = defaultdict(list)

    def reflect(parent, field, examples):
        trials = history[parent["prompt"], parent["tools"], field]
        score = mean(ex["score"] for ex in examples)
        index = _mutate(variants[field], parent[field], score, trials)
        # An odd epoch may be padded with a repeated ID.
        for ex in examples:
            pending[ex["task_id"]].append((trials, index, ex["score"]))
        return variants[field][index]

    def run(key, candidate):
        score, trace = evaluate(key, candidate)
        if pending.get(key):
            trials, index, before = pending[key].pop()
            trials.append((index, score - before))
        return score, trace

    return evolution.optimize(train, dev, initial, run, reflect, budget, seed)


def _batches(train, rounds, seed):
    """Shuffle each epoch and avoid duplicates within a two-episode batch."""
    rng = Random(seed)
    ids = []
    while len(ids) < rounds * 2:
        epoch = rng.sample(train, len(train))
        if len(ids) % 2 and ids[-1] == epoch[0]:
            epoch.reverse()
        ids.extend(epoch)
    # The scheduler requires unique path-safe IDs, even on repeated epochs.
    return {f"batch-{i}": ids[2 * i : 2 * i + 2] for i in range(rounds)}


def _stream(batches, initial, evaluate, variants):
    """Run the upstream k=1 schedule, returning train-ranked distinct edits."""
    from benchmark.harness import google

    def execute(batch, candidate):
        scores, traces = zip(*(evaluate(key, candidate) for key in batches[batch]))
        return {"scores": scores, "traces": traces}

    observed = {}

    def edit(batch, stage, base, runs, memory):
        scores = runs["base"]["trace"]["scores"]

        def trials(field):
            return [pair for lesson in memory for pair in lesson[field]]

        if stage in _FIELDS:
            field = _FIELDS[stage]
            bank = variants[field]
            index = _mutate(bank, base[field], mean(scores), trials(field))
            return {**base, field: bank[index]}

        def gains(label):
            after = runs[label]["trace"]["scores"]
            return [a - b for a, b in zip(after, scores, strict=True)]

        joint = base.copy()
        lesson = {}
        for label, field in _FIELDS.items():
            text = runs[label]["candidate"][field]
            index = variants[field].index(text)
            diffs = gains(label)
            lesson[field] = [(index, diff) for diff in diffs]
            # Keep improvements. Break train ties with evidence from the
            # actual upstream experience library, reset at each fit.
            gain = mean(diffs)
            if gain > 0 or (
                gain == 0 and sum(d for i, d in trials(field) if i == index) > 0
            ):
                joint[field] = text
        if stage == "agg1":
            return joint
        if stage != "experience":
            raise ValueError("Unexpected Harness² stage")
        observed[batch] = {
            label: (runs[label]["candidate"], mean(gains(label)))
            for label in (*_FIELDS, "agg1")
        }
        return lesson

    with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
        chosen = google.optimize(list(batches), initial, execute, edit, Path(tmp))

    # A composition can coincide with a probe or the base. Count all four
    # executions but give each candidate only one vote per training batch.
    gains = defaultdict(list)
    for batch in batches:
        rows = observed[batch]
        if chosen[batch] != rows["agg1"][0]:
            raise RuntimeError("Unexpected Harness² composition")
        seen = set()
        for candidate, gain in rows.values():
            pair = candidate["prompt"], candidate["tools"]
            if candidate != initial and pair not in seen:
                gains[pair].append(gain)
                seen.add(pair)
    ranked = sorted(gains, key=lambda pair: mean(gains[pair]), reverse=True)
    return [{"prompt": p, "tools": t} for p, t in ranked]


def _harness2(train, dev, initial, evaluate, variants, budget, seed):
    # Reserve about a third of the cap for complete dev passes, including
    # the seed. One base, two edits and one composition cost 8 train calls.
    size = len(dev)
    space = len(variants["prompt"]) * len(variants["tools"])
    passes = min(space, max(2, budget // (3 * size)))
    rounds = max(0, (budget - passes * size) // 8)

    def validate(candidate):
        return sum(evaluate(key, candidate)[0] for key in dev) / size

    best, score = initial.copy(), validate(initial)
    calls = size
    curve = [{"calls": calls, "best_score": score}]
    candidates = 1
    if rounds:
        ranked = _stream(_batches(train, rounds, seed), initial, evaluate, variants)
        for _ in range(rounds):
            calls += 8
            curve.append({"calls": calls, "best_score": score})
        for candidate in ranked[: (budget - calls) // size]:
            value = validate(candidate)
            calls += size
            candidates += 1
            if value > score:
                best, score = candidate, value
            curve.append({"calls": calls, "best_score": score})
    return best, {
        "calls": calls,
        "best_score": score,
        "iterations": rounds,
        "candidates": candidates,
        "curve": curve,
    }


def fit(method, train, dev, initial, evaluate, variants, budget, seed):
    """Return a frozen candidate and the cost curve of best full-dev means.

    evaluate(episode_id, candidate) returns (normalized score, public trace).
    The cap includes the seed, repeated training executions and selection.
    """
    if method not in ("gepa", "harness2"):
        raise ValueError("Expected gepa or harness2")
    if len(train) < 2 or not dev or type(budget) is not int or budget < len(dev):
        raise ValueError("Need two train episodes and budget for a full dev pass")
    if len(set(train + dev)) != len(train) + len(dev):
        raise ValueError("Expected distinct, disjoint train and dev IDs")
    if set(initial) != {"prompt", "tools"} or variants.keys() != initial.keys():
        raise ValueError("Expected prompt and tools")
    for field, bank in variants.items():
        if (
            not all(isinstance(v, str) for v in bank)
            or len(bank) < 2
            or len(set(bank)) != len(bank)
            or initial[field] not in bank
        ):
            raise ValueError(f"Expected distinct {field} variants including the seed")

    # Verify the upstream ledger independently. The two Harness² probes can
    # execute concurrently, so reserve each episode before calling the worker.
    lock = Lock()
    calls = 0

    def run(key, candidate):
        nonlocal calls
        with lock:
            if calls >= budget:
                raise RuntimeError("Rollout would exceed the fitting budget")
            calls += 1
        score, trace = evaluate(key, candidate.copy())
        if not 0 <= score <= 1:
            raise ValueError("Expected a normalized harness score")
        return float(score), trace

    optimizer = _gepa if method == "gepa" else _harness2
    winner, stats = optimizer(train, dev, initial, run, variants, budget, seed)
    if calls != stats["calls"]:
        raise RuntimeError("Inconsistent fitting rollout count")
    return winner, stats
