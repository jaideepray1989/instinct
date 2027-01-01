"""Validation-only architecture search and a separate, paired held-out judge."""

import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor

from .metrics import Evaluate, choose, normalize
from .policy import available, schedule
from .suite import (
    DRAWS,
    EDITS,
    MIXES,
    POLICIES,
    PREFERENCES,
    SETTINGS,
    SIZES,
    SOURCES,
    TASKS,
)


def encode(obj):
    return json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":"))


def digest(obj):
    return hashlib.sha256(encode(obj).encode()).hexdigest()


def save(path, rows):
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            print(encode(row), file=stream)


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def session(task, propose, evaluate):
    """Trusted extension point. The proposer sees only finished validation trials."""
    trials = [{"model": "shared", "validation": evaluate("shared")}]
    for _ in range(EDITS):
        name = propose(task, json.loads(encode(trials)))
        if name not in available(task) or name in [row["model"] for row in trials]:
            raise ValueError("Use a distinct compatible architecture for each edit")
        trials.append({"model": name, "validation": evaluate(name)})
    return trials, choose(trials)


def runner(root, task, draw, split):
    """Fit with a common per-draw seed. Cache only exact matches in this task and split."""
    import torch

    from .models import fit, load_packet

    torch.set_num_threads(1)
    train, labels, _, stats = load_packet(root, task.domain, "train")
    features, outcomes, clusters, _ = load_packet(root, task.domain, split, stats)
    judge = Evaluate(outcomes[:, :, task.columns], SIZES[task.domain][1])
    seed = draw + (10000 if split == "validation" else 20000)
    cache = {}

    def evaluate(name):
        if name not in cache:
            out = fit(name, train, labels[:, :, task.columns], features, seed)
            cache[name] = normalize(out)
        return cache[name]

    return evaluate, judge, clusters


def validate(args):
    root, task, draw = args
    menus, receipt = schedule(task, draw)
    fit, judge, _ = runner(root, task, draw, "validation")
    table = {}

    def evaluate(model):
        if model not in table:
            pred = fit(model)
            table[model] = [judge.at(pred, mix)[0] for mix in MIXES]
        return table[model]

    locks = {"shared": choose([{"model": "shared", "validation": evaluate("shared")}])}
    for arm in POLICIES[1:]:
        proposals = iter(menus[arm])
        _, locks[arm] = session(
            task, lambda task, history, it=proposals: next(it), evaluate
        )
    return {
        "task": task.name,
        "draw": draw,
        "menus": menus,
        "memory": receipt,
        "trials": table,
        "locks": locks,
    }


def check(rows):
    expected = [(task.name, draw) for task in TASKS for draw in DRAWS]
    if [(r["task"], r["draw"]) for r in rows] != expected:
        raise ValueError("Missing, duplicated or reordered task draws")
    tasks = {task.name: task for task in TASKS}
    for row in rows:
        menus, receipt = schedule(tasks[row["task"]], row["draw"])
        if menus != row["menus"] or receipt != row["memory"]:
            raise ValueError("Menu or memory evidence changed")
        table = row["trials"]
        if set(table) != {"shared"}.union(*menus.values()) or set(row["locks"]) != set(
            POLICIES
        ):
            raise ValueError("Unexpected trial or arm")
        for arm, menu in menus.items():
            if len(menu) != (0 if arm == "shared" else EDITS):
                raise ValueError("Bad search budget")
            trials = [{"model": m, "validation": table[m]} for m in ["shared", *menu]]
            if choose(trials) != row["locks"][arm]:
                raise ValueError("Choice differs from validation lock")


def refit(args):
    import numpy as np

    root, task, row = args
    fit, judge, clusters = runner(root, task, row["draw"], "test")
    cache, results, contributions = {}, {}, {}
    for arm, points in row["locks"].items():
        results[arm] = []
        delta = np.zeros(len(clusters))
        for w, choice in zip(PREFERENCES, points, strict=True):
            key = choice["model"], choice["mix"]
            if key not in cache:
                cache[key] = judge.at(fit(key[0]), key[1])
            pair, influence = cache[key]
            results[arm].append(pair)
            if 0 < w < 1:
                delta += (w * influence[:, 0] + (1 - w) * influence[:, 1]) / 3
        contributions[arm] = delta
    # Compute aligned cluster contributions in memory only. No query or user IDs in results.
    ids, indices = np.unique(clusters, return_inverse=True)
    by_arm = {a: np.bincount(indices, weights=v) for a, v in contributions.items()}
    record = {
        "task": task.name,
        "draw": row["draw"],
        "locked": digest(row),
        "active": judge.count.tolist(),
        "slates": len(clusters),
        "clusters": len(ids),
        "test": results,
    }
    return record, ids, by_arm


def run_parallel(fn, jobs, workers):
    if workers < 1:
        raise ValueError("Expected a positive number of workers")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(fn, jobs):
            item = row if isinstance(row, dict) else row[0]
            print(fn.__name__, item["task"], item["draw"], flush=True)
            yield row


def search(packets, output, workers):
    output.mkdir(parents=True, exist_ok=True)
    jobs = [(packets, t, d) for t in TASKS for d in DRAWS]
    rows = list(run_parallel(validate, jobs, workers))
    check(rows)
    save(output / "locks.jsonl", rows)
    print("Validation lock SHA-256", digest(rows))


def score(packets, output, workers, expected):
    rows = read(output / "locks.jsonl")
    if digest(rows) != expected:
        raise ValueError("Expected a matching validation commitment")
    check(rows)

    import numpy as np

    tasks = {t.name: t for t in TASKS}
    jobs = [(packets, tasks[r["task"]], r) for r in rows]
    records = []
    totals = {arm: {key: {} for key in SOURCES} for arm in POLICIES if arm != "plain"}
    for record, ids, by_arm in run_parallel(refit, jobs, workers):
        records.append(record)
        source = SETTINGS[tasks[record["task"]].domain].source
        for arm, groups in totals.items():
            contributions = (by_arm[arm] - by_arm["plain"]) / len(rows)
            for unit, contribution in zip(ids, contributions, strict=True):
                group = groups[source]
                group[unit] = group.get(unit, 0.0) + float(contribution)
    variance = {}
    for arm, groups in totals.items():
        variance[arm] = {}
        for name, group in groups.items():
            values = np.array(list(group.values()))
            if len(values) < 2 or not math.isclose(
                float(values.sum()), 0.0, abs_tol=1e-8
            ):
                raise ValueError("Invalid cluster contributions")
            variance[arm][name] = {
                "count": len(group),
                "sum_squares": float(values @ values),
            }
    save(output / "scores.jsonl", records)
    save(
        output / "audit.jsonl",
        [
            {
                "locks": expected,
                "scores": digest(records),
                "variance": variance,
            }
        ],
    )
