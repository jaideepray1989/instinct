"""Fit each harness independently, lock one artifact per run and replay offline."""

import json
import math
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from statistics import mean
from threading import Lock

from benchmark.harness import data, refit

from . import evaluation, split
from .fit import fit
from .suite import CATALOG, Suite

METHODS = ("gepa", "harness2")
SEEDS = (17, 41, 73)
BUDGET = 192
RESULTS = Path(__file__).with_name("results")


def _write(path, obj):
    with path.open("x", encoding="utf-8") as file:
        json.dump(obj, file, allow_nan=False, indent=2)
        file.write("\n")


def research(suite, task, optimizer, seed):
    """Run a trusted optimizer callback with public inputs only. Return one artifact.

    optimizer(train, dev, initial, evaluate, variants, budget, seed) returns
    (candidate, metadata). The harness must validate before any test execution.
    No held-out measurements are loaded by this API.
    """
    groups = suite.examples(task)
    run = suite.feedback(task)
    calls = 0
    lock = Lock()

    def evaluate(key, candidate):
        nonlocal calls
        with lock:
            if calls >= BUDGET:
                raise ValueError("Research budget exhausted")
            calls += 1
        return run(key, candidate)

    artifact, stats = optimizer(
        groups["train"],
        groups["dev"],
        task.starter,
        evaluate,
        task.variants,
        BUDGET,
        seed,
    )
    task.validate(artifact)
    return {"artifact": artifact.copy(), "stats": stats, "calls": calls}


def _fit_task(name, *, suite_type):
    suite = suite_type()
    task = suite.catalog[name]
    runs = {}
    for method in METHODS:
        for seed in SEEDS:
            runs[f"{method}-{seed}"] = research(suite, task, partial(fit, method), seed)
    return runs


def _check_run(task, method, record, dev, evaluate):
    """Recompute the winner's dev score and check the optimization ledger."""
    artifact, stats = record["artifact"], record["stats"]
    task.validate(artifact)
    curve = stats["curve"]
    costs = [r["calls"] for r in curve]
    scores = [r["best_score"] for r in curve]
    size = len(dev)
    n, passes = stats["iterations"], stats["candidates"]
    expected = (4 if method == "gepa" else 8) * n + size * passes
    if (
        any(type(v) is not int or v < 0 for v in [n, passes, *costs])
        or not costs
        or not passes
        or costs[0] != size
        or costs != sorted(set(costs))
        or not record["calls"] == stats["calls"] == costs[-1] == expected <= BUDGET
        or not scores == sorted(scores)
        or not all(0 <= x <= 1 for x in scores)
        or len(curve) != (1 + n if method == "gepa" else passes + n)
        or stats["best_score"] != scores[-1]
    ):
        raise ValueError("Invalid optimizer cost or development curve")
    for step in range(1, len(costs)):
        cost = costs[step] - costs[step - 1]
        if method == "gepa":
            allowed = (4, 4 + size)
            train_only = cost == 4
        else:
            train_only = step <= n
            allowed = (8,) if train_only else (size,)
        if cost not in allowed or (train_only and scores[step] != scores[step - 1]):
            raise ValueError("Unexpected optimizer step or development feedback")
    if method == "gepa" and expected + 4 + size <= BUDGET:
        raise ValueError("GEPA stopped before the budget limit")
    for candidate, target in [(task.starter, scores[0]), (artifact, scores[-1])]:
        value = mean(evaluate(k, candidate)[0] for k in dev)
        if not math.isclose(value, target, abs_tol=1e-12):
            raise ValueError("Frozen artifact does not match its development score")


def apply(suite, task, candidate):
    """No optimization or access to test outcomes during deployment."""
    task.validate(candidate)
    return {
        key: suite.execute(task, key, candidate) for key in suite.examples(task)["test"]
    }


def decisions(suite, plan):
    runs = plan["runs"]
    if (
        not runs
        or not set(runs) <= suite.catalog.keys()
        or plan["budget"] != BUDGET
        or plan["inputs"] != suite.fingerprint(list(runs))
    ):
        raise ValueError("Benchmark inputs changed")
    decisions = {}
    for name, records in runs.items():
        task = suite.catalog[name]
        groups = suite.examples(task)
        evaluate = suite.feedback(task)
        if records.keys() != {f"{m}-{s}" for m in METHODS for s in SEEDS}:
            raise ValueError("Missing fitted harness")
        rows = {"starter": apply(suite, task, task.starter)}
        for label, run in records.items():
            _check_run(task, label.split("-")[0], run, groups["dev"], evaluate)
            rows[label] = apply(suite, task, run["artifact"])
        decisions[name] = rows
    return decisions


def optimize(folder, names, workers=1, *, suite_type=Suite):
    """This step never reads the panel file, including for partial runs."""
    suite = suite_type()
    if (
        not names
        or len(set(names)) != len(names)
        or not set(names) <= suite.catalog.keys()
    ):
        raise ValueError("Choose distinct tasks from a single track")
    folder = Path(folder)
    folder.mkdir(exist_ok=False, parents=True)
    with ProcessPoolExecutor(max_workers=min(workers, len(names))) as pool:
        runs = dict(
            zip(
                names,
                pool.map(partial(_fit_task, suite_type=suite_type), names),
                strict=True,
            )
        )
    plan = {"budget": BUDGET, "inputs": suite.fingerprint(names), "runs": runs}
    traces = decisions(suite, plan)
    plan["lock"] = data.digest([plan, traces])
    _write(folder / "plan.json", plan)
    return plan


def frozen(suite, folder):
    path = Path(folder) / "plan.json"
    plan = json.loads(path.read_text(encoding="utf-8"))
    lock = plan.pop("lock")
    traces = decisions(suite, plan)
    if data.digest([plan, traces]) != lock:
        raise ValueError("Optimization or decision lock changed")
    return plan, traces


def test_keys(traces):
    return sorted({key for rows in traces.values() for key in rows["starter"]})


def measure(folder, workers, *, suite=None):
    """All arms are measured, so new submitted artifacts can use the same panels."""
    if suite is None:
        suite = Suite()
    _, traces = frozen(suite, folder)
    panels = split.panels(suite.episodes, test_keys(traces))
    m = refit.refit(
        panels, Path(folder) / "private-panels", workers, tasks=suite.episodes
    )
    _write(
        Path(folder) / "panels.json",
        {"panels": data.digest(panels), "measurements": m, "digest": data.digest(m)},
    )


def measurements(suite, folder, keys):
    raw = json.loads((Path(folder) / "panels.json").read_text(encoding="utf-8"))
    m = raw["measurements"]
    if (
        set(m) != set(keys)
        or raw["digest"] != data.digest(m)
        or raw["panels"] != data.digest(split.panels(suite.episodes, keys))
    ):
        raise ValueError("Panel measurements or coverage changed")
    for key, packs in m.items():
        item = suite.episodes[key]
        indices = {str(i) for i in range(len(item.options) + 1)}
        if len(packs) != (2 if item.suite == "discovery" else 1) or any(
            pack.keys() != indices
            or any(
                len(v) != 3
                or any(type(x) not in (int, float) or not math.isfinite(x) for x in v)
                for v in pack.values()
            )
            for pack in packs
        ):
            raise ValueError(f"Invalid refit panel for {key}")
    return m


def score(suite, task, traces, panels):
    return {
        key: evaluation.heldout(task, suite.episodes[key], trace, panels[key])
        for key, trace in traces.items()
    }


def replay(folder=RESULTS, *, suite=None):
    if suite is None:
        suite = Suite()
    plan, traces = frozen(suite, folder)
    if (
        Path(folder).resolve() == RESULTS.resolve()
        and plan["runs"].keys() != CATALOG.keys()
    ):
        raise ValueError("Incomplete published suite")
    panels = measurements(suite, folder, test_keys(traces))
    return {
        name: {
            label: score(suite, CATALOG[name], trace, panels)
            for label, trace in rows.items()
        }
        for name, rows in traces.items()
    }
