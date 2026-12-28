"""Compare a locked design with the best design found by a complete menu screen.

A task's reference is the design with the best eligible validation gain among all
settings of its menu. No test result influenced that choice, so a researcher can
find the same design. A reviewed custom model can beat it.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

from . import scoring, study
from .engine import (
    OWNERS,
    TASKS,
    VALIDATION,
    compare,
    evaluate,
    public_data,
    size,
    task_ids,
)

SUITES = ("search", "transfer", "plateau")
RESULTS = Path(__file__).with_name("results")


@lru_cache(maxsize=1)
def _records():
    lines = (RESULTS / "references.jsonl").read_text(encoding="utf-8").splitlines()
    return {row["task"]: row for row in map(json.loads, lines)}


def record(task):
    row = _records().get(task.id)
    if row is None:
        raise ValueError(f"No reference design for {task.id}")
    options = list(task.grid())
    elements = sum(size(OWNERS[task.id].build(task, dict(row["config"]))))
    if (
        row["protocol"] != study.fingerprint(task)
        or row["config"] not in options
        or row["screened"] != len(options)
        or row["validation"]["parameters"] + row["validation"]["buffers"] != elements
    ):
        raise ValueError(f"The reference design for {task.id} is out of date")
    return row


def assess(task, run, result, row, scores):
    """Report the share of the reference gain reached by the locked design."""
    elements = row["validation"]["parameters"] + row["validation"]["buffers"]
    start = scoring.measurement(result["baseline"], result["baseline_size"])
    best = scoring.measurement(scores, elements)
    final = scoring.measurement(result["final"], result["final_size"])
    base_size = result["baseline_size"]
    gap = compare(task, start, best)["gain"]
    useful = scoring.minimum(task, start["score"], base_size, base_size)
    share = matched = None
    # Without a practical reference gain there is no distance to measure.
    if gap is not None and gap >= useful:
        eligible = result["eligible"]
        gain = compare(task, start, final)["gain"] if eligible else 0.0
        share = min(1.0, max(0.0, gain / gap))
        slack = scoring.minimum(task, best["score"], elements, base_size)
        matched = eligible and gain >= gap - slack
    trial = {"validation": row["validation"]}
    rival = scoring.assess(
        task,
        {**run, "trials": [*run["trials"], trial]},
        result,
        incumbent=len(run["trials"]) + 1,
        scores=scores,
        size=elements,
    )
    return {
        "record": study.digest(row),
        "scores": scores,
        "elements": elements,
        "share": share,
        "matched": matched,
        "beaten": bool(result["eligible"] and rival["confirmed"]),
    }


def score(task, run, result, test, seeds):
    """Refit the reference on the seeds and test data of the locked design."""
    row = record(task)
    candidate = {"config": row["config"]}
    selected = run["trials"][run["lock"]["selected"] - 1]["candidate"]
    if candidate == selected:
        scores = result["final"]
    elif candidate == {"config": task.baseline}:
        scores = result["baseline"]
    else:
        fits = evaluate(task, candidate, seeds, test)["fits"]
        scores = [fit["score"] for fit in fits]
        result["refit_cpu_seconds"] += sum(fit["cpu_seconds"] for fit in fits)
    return assess(task, run, result, row, scores)


def measure(job):
    key, config = job
    task = TASKS[key]
    data = public_data(key, "val")
    try:
        found = evaluate(task, {"config": config}, VALIDATION, data)
    except (RuntimeError, TimeoutError, ValueError) as error:
        return {"task": key, "config": config, "error": str(error)}
    return {
        "task": key,
        "config": config,
        "validation": {k: found[k] for k in ("score", "parameters", "buffers")},
    }


def choose(task, rows):
    """Apply the suite's own validation rule to every measured setting."""
    start = next(r["validation"] for r in rows if r["config"] == task.baseline)
    trials = [
        {
            "candidate": {"config": r["config"]},
            "validation": r["validation"],
            **compare(task, start, r["validation"]),
        }
        for r in rows
        if "error" not in r
    ]
    best = study.best_trial(task, trials)
    return {
        "task": task.id,
        "protocol": study.fingerprint(task),
        "config": best["candidate"]["config"],
        "validation": best["validation"],
        "screened": len(rows),
    }


def screen(keys, workers=1):
    jobs = [(key, config) for key in keys for config in TASKS[key].grid()]
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        rows = list(pool.map(measure, jobs, chunksize=4))
    return [choose(TASKS[key], [r for r in rows if r["task"] == key]) for key in keys]


def main():
    parser = argparse.ArgumentParser(
        description="Train every menu setting on validation and save the best designs."
    )
    parser.add_argument("--suite", choices=SUITES, help="Screen one suite")
    parser.add_argument("--workers", type=int, default=1, help="Parallel processes")
    parser.add_argument("--out", type=Path, required=True, help="New JSON Lines file")
    args = parser.parse_args()
    keys = [
        key
        for key in task_ids()
        if TASKS[key].suite in SUITES and args.suite in (None, TASKS[key].suite)
    ]
    with args.out.open("x", encoding="utf-8") as file:
        for row in screen(keys, args.workers):
            file.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
    print(f"Saved {len(keys)} reference designs to {args.out}")


if __name__ == "__main__":
    main()
