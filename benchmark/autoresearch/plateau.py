"""Four-trial starts, constructed on validation only and scored against the incumbent."""

import json
import random
from copy import deepcopy
from pathlib import Path

from . import engine, scoring, study

ROOT = Path(__file__).parent / "results"
SCREEN = 32
PREFIX = 4
EPS = 1e-9


def panel(task):
    """The first eight are exactly the regular random control, with 24 extra probes."""
    choices = list(task.grid())[1:]
    control = random.Random(engine.public_seed(task, "control")).sample(choices, 7)
    random.Random(engine.public_seed(task, "screen")).shuffle(choices)
    return [task.baseline, *control, *[c for c in choices if c not in control]][:SCREEN]


def record(task):
    if not task.policy.plateau:
        raise ValueError("Plateau starts are available only in the plateau suite")
    path = ROOT / "plateaus.jsonl"
    run = next(
        (
            r
            for r in map(json.loads, path.read_text().splitlines())
            if r["task"] == task.id
        ),
        None,
    )
    if run is None:
        raise ValueError(f"No plateau for {task.id}")
    study.check_lock(run)
    rows = run["trials"]
    if (
        len(rows) != PREFIX
        or run["lock"]["invalid"]
        or run["lock"]["selected"] != run["lock"]["validation_best"]
        or run["lock"]["selected"] > 2
        or len({study.digest(r["candidate"]) for r in rows}) != PREFIX
    ):
        raise ValueError(f"Invalid plateau for {task.id}")
    return run


def resume(task):
    original = record(task)
    return {
        "task": task.id,
        "protocol": original["protocol"],
        "plateau": original["commitment"],
        "scoring": scoring.RULE_ID,
        "trials": original["trials"],
    }


def screen(task, measurements):
    """Build a development fixture from a fixed sample. No final data are used."""
    if not task.policy.plateau or len(measurements) != SCREEN:
        raise ValueError("Expected one plateau development panel")
    candidates = []
    for cfg, v in zip(panel(task), measurements, strict=True):
        candidates.append(
            {
                "candidate": {"config": cfg},
                "validation": v,
                **engine.compare(task, measurements[0], v),
            }
        )

    # Aim for four validation improvements still available in the sample. Prefer
    # an incumbent which has already improved, when the panel permits one.
    def value(r):
        return r["gain"] if r["eligible"] else float("-inf")

    improvements = sorted(
        (r for r in candidates[1:] if value(r) > EPS), key=value, reverse=True
    )
    if not improvements:
        raise ValueError(f"No validation improvement in panel for {task.id}")
    starts = improvements[4:] + improvements[:4][::-1] + candidates[1:]
    for second in starts:
        incumbent = study.best_trial(task, [candidates[0], second])
        if value(improvements[0]) <= value(incumbent) + EPS:
            continue
        misses = [
            r
            for r in candidates[1:]
            if r is not second and study.best_trial(task, [incumbent, r]) is incumbent
        ]
        if len(misses) >= 2:
            break
    else:
        raise ValueError(f"No two consecutive misses in panel for {task.id}")
    trial_rows = deepcopy([candidates[0], second, *misses[:2]])
    for n, row in enumerate(trial_rows, 1):
        row.update(
            trial=n,
            hypothesis="Measure the unchanged starter."
            if n == 1
            else "Replay a fixed development probe in the supplied plateau history.",
        )
    run = {"task": task.id, "protocol": study.fingerprint(task), "trials": trial_rows}
    study.lock(run)
    return run


def check_prefix(run):
    """Verify the initial history before executing any submitted code."""
    prefix = record(engine.recorded_task(run["task"]))
    if run["task"] != prefix["task"]:
        # Recreate the original prefix receipt for a previously locked session.
        prefix["task"] = run["task"]
        del prefix["commitment"]
        prefix["commitment"] = study.digest(prefix)
    if (
        run["plateau"] != prefix["commitment"]
        or run["trials"][:PREFIX] != prefix["trials"]
    ):
        raise ValueError("Plateau history differs from the supplied start")
    return prefix


def score_delta(run, result, test, seeds):
    """Report a frozen resume attempt relative to its pre-search incumbent."""
    task = engine.recorded_task(run["task"])
    prefix = check_prefix(run)
    n = prefix["lock"]["selected"]
    incumbent = prefix["trials"][n - 1]
    selected = run["trials"][run["lock"]["selected"] - 1]
    if n == 1:
        old = result["baseline"]
    elif selected["candidate"] == incumbent["candidate"]:
        old = result["final"]
    else:
        other = engine.evaluate(task, incumbent["candidate"], seeds, test)
        old = [f["score"] for f in other["fits"]]
        result["refit_cpu_seconds"] += sum(f["cpu_seconds"] for f in other["fits"])
    v = incumbent["validation"]
    old_size = v["parameters"] + v["buffers"]
    sign = -1 if task.metric in ("nll", "rmse") else 1
    delta = [sign * (a - b) for a, b in zip(result["final"], old, strict=True)]
    assessment = scoring.assess(task, run, result, n, old, old_size)
    result["assessment"] = assessment
    if not assessment["eligible"]:
        result.update(eligible=False, gain=None)
    return {
        "incumbent": n,
        "incumbent_scores": old,
        "incumbent_size": old_size,
        "validation_delta": assessment["validation_delta"],
        "paired_quality_deltas": delta,
        "test_delta": assessment["delta"],
        "confirmed": assessment["confirmed"],
        "supported": assessment["supported"],
    }
