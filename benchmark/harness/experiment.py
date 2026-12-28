"""Leave one architecture family out. Freeze all choices before any refits."""

import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from dataclasses import asdict
from io import StringIO
from itertools import pairwise
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from . import data, evolution, policy, ranking

SEEDS = (17, 41, 73)
DEV_SIZE = 8
ARMS = ("base", "gepa", "harness2", "portfolio")
METHODS = ("gepa", "harness2")


def split(tasks, family, seed):
    # One stream per held-out family. No task in that family appears in GEPA's
    # mutation minibatches or its validation set. Reset both optimizers here.
    test = [key for key, task in tasks.items() if task.family == family]
    rest = [key for key in tasks if key not in test]
    if not test:
        raise ValueError("Unknown architecture family")
    rng = Random(f"{family}-{seed}")
    rng.shuffle(test)
    rng.shuffle(rest)
    return rest[DEV_SIZE:], rest[:DEV_SIZE], test


def fit_fold(job):
    from . import google

    family, seed, cache, root = job
    tasks = data.load_tasks()
    orders = ranking.rankings(tasks, cache)
    train, dev, test = split(tasks, family, seed)

    def run(key, candidate):
        return policy.execute(tasks[key], orders[key], candidate)

    def evaluate(key, candidate):
        if key in test:
            raise ValueError("Held-out task in GEPA optimization")
        trace = run(key, candidate)
        return policy.train_score(tasks[key], trace["pick"]), trace

    best, stats = evolution.optimize(
        train, dev, policy.INITIAL, evaluate, policy.Reflect(), 3 * len(test), seed
    )
    # Keep native library files isolated by fold. Retain the edit and choice
    # record needed for replay, without shipping temporary framework workspaces.
    with TemporaryDirectory(dir=root) as tmp, redirect_stdout(StringIO()):
        adapted = google.optimize(test, policy.INITIAL, run, policy.edit, Path(tmp))
    return {
        "family": family,
        "seed": seed,
        "gepa": policy.encode(best),
        "stats": stats,
        "harness2": {key: policy.encode(adapted[key]) for key in test},
    }


def replay_stream(test, tasks, orders):
    """Reconstruct all four executions independently of the upstream scheduler."""
    memory = []
    for key in test:
        runs = {}
        for stage in ("base", "inv1", "dom1", "agg1"):
            visible = {"base": runs["base"]} if stage in ("inv1", "dom1") else runs
            candidate = (
                policy.INITIAL
                if stage == "base"
                else policy.edit(key, stage, policy.INITIAL, visible, memory)
            )
            runs[stage] = {
                "candidate": candidate,
                "trace": policy.execute(tasks[key], orders[key], candidate),
            }
        memory.append(policy.edit(key, "experience", policy.INITIAL, runs, []))
        yield key, runs


def arms(gepa, adapted):
    """Cross the fitted components back with the initial harness for diagnostics."""
    pair = {"gepa": gepa, "harness2": adapted}
    values = {"base": [0, 0], **pair}
    for name, (prompt, tools) in pair.items():
        values[name + "_prompt"] = [prompt, 0]
        values[name + "_tools"] = [0, tools]
    return values


def _check_stats(fold, tasks, orders, dev, n):
    stats = fold["stats"]
    harness = policy.decode(fold["gepa"])
    score = sum(
        policy.train_score(
            tasks[key], policy.execute(tasks[key], orders[key], harness)["pick"]
        )
        for key in dev
    ) / len(dev)
    curve = stats["curve"]
    costs = [step["calls"] for step in curve]
    best = [step["best_score"] for step in curve]
    if (
        stats["calls"] != costs[-1]
        or costs[0] != len(dev)
        or not 0 <= 3 * n - costs[-1] < 4 + len(dev)
        or len(costs) != stats["iterations"] + 1
        or stats["calls"] != 4 * stats["iterations"] + len(dev) * stats["candidates"]
        or any(b - a not in (4, 4 + len(dev)) for a, b in pairwise(costs))
        or best != sorted(best)
        or abs(best[-1] - score) > 1e-10
        or abs(stats["best_score"] - score) > 1e-10
    ):
        raise ValueError("Inconsistent GEPA ledger or validation score")


def menu_digest(tasks):
    return data.digest({key: asdict(task) for key, task in tasks.items()})


def decisions(plan, tasks, orders):
    """Validate the optimization record and recover model indices without refitting."""
    if plan["rankings"] != data.digest(orders) or plan["menus"] != menu_digest(tasks):
        raise ValueError("Changed validation data or model responses")
    expected = [(f, s) for f in plan["families"] for s in SEEDS]
    if (
        len(set(expected)) != len(expected)
        or not expected
        or expected != [(r["family"], r["seed"]) for r in plan["folds"]]
    ):
        raise ValueError("Incomplete or duplicate folds")
    picks = {}
    for fold in plan["folds"]:
        seed = fold["seed"]
        _, dev, test = split(tasks, fold["family"], seed)
        _check_stats(fold, tasks, orders, dev, len(test))
        if list(fold["harness2"]) != test:
            raise ValueError("Wrong stream order")
        for key, runs in replay_stream(test, tasks, orders):
            final = runs["agg1"]
            pair = fold["harness2"][key]
            if pair != policy.encode(final["candidate"]):
                raise ValueError(f"Cannot reproduce Harness² selection for {key}")
            row = picks.setdefault(key, {})
            for name, indices in arms(fold["gepa"], pair).items():
                trace = policy.execute(tasks[key], orders[key], policy.decode(indices))
                row[f"{name}-{seed}"] = trace["pick"]
            # Same inference budget as Harness², fixed schedule, no adaptation.
            portfolio = [
                policy.execute(tasks[key], orders[key], policy.decode([i, i]))
                for i in range(4)
            ]
            row[f"portfolio-{seed}"] = max(portfolio, key=lambda t: t["value"])["pick"]
    return dict(sorted(picks.items()))


def save(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, allow_nan=False, separators=(",", ":"))
        stream.write("\n")


def fit(root, workers=1, family=None, cache=ranking.CACHE):
    root = Path(root).resolve()
    if workers < 1 or root.is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError(
            "Use a positive worker count and a new folder outside the checkout"
        )
    tasks = data.load_tasks()
    orders = ranking.rankings(tasks, cache)
    families = sorted({t.family for t in tasks.values()})
    if family:
        if family not in families:
            raise ValueError("Unknown family")
        families = [family]
    root.mkdir(parents=True, exist_ok=False, mode=0o700)
    jobs = [(f, s, cache, root) for f in families for s in SEEDS]
    folds = []
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        for record in pool.map(fit_fold, jobs):
            folds.append(record)
            print(
                f"Optimized {len(folds)}/{len(jobs)} {record['family']} seed {record['seed']}",
                flush=True,
            )
    plan = {
        "families": families,
        "folds": folds,
        "rankings": data.digest(orders),
        "menus": menu_digest(tasks),
    }
    picks = decisions(plan, tasks, orders)
    plan["lock"] = data.digest(picks)
    save(root / "plan.json", plan)
    return picks


def score(root, workers=1, cache=ranking.CACHE):
    from .refit import refit

    root = Path(root)
    tasks = data.load_tasks()
    plan = json.loads((root / "plan.json").read_text())
    picks = decisions(plan, tasks, ranking.rankings(tasks, cache))
    if plan["lock"] != data.digest(picks):
        raise ValueError("Changed model selections")
    measurements = refit(picks, root / "evaluator", workers)
    save(
        root / "refits.json",
        {
            "lock": plan["lock"],
            "digest": data.digest(measurements),
            "measurements": measurements,
        },
    )
