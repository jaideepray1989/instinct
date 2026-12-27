"""Reproduce or verify the plateau validation screen without using a held-out pack."""

import argparse
import json
import math
from statistics import mean

from . import engine, plateau


def check_measurement(v):
    fits = v["fits"]
    if (
        [r["seed"] for r in fits] != list(engine.VALIDATION)
        or not math.isfinite(v["score"])
        or v["score"] != mean(r["score"] for r in fits)
        or not 0
        < v["parameters"]
        <= v["parameters"] + v["buffers"]
        <= engine.MAX_PARAMETERS
        or any(v[k] != r[k] for k in ("parameters", "buffers") for r in fits)
    ):
        raise ValueError("Inconsistent screening measurement")


def audit(task, control, probes):
    configs = plateau.panel(task)
    prior = control["trials"]
    if [r["candidate"]["config"] for r in prior] != configs[: engine.BUDGET]:
        raise ValueError(f"Incorrect control order for {task.id}")
    measurements = [r["validation"] for r in prior] + probes
    for v in measurements:
        check_measurement(v)
    start = plateau.screen(task, measurements)
    if start != plateau.record(task):
        raise ValueError(
            f"Screen does not reproduce the released plateau for {task.id}"
        )
    incumbent = start["trials"][start["lock"]["selected"] - 1]
    gains = [engine.compare(task, measurements[0], v)["gain"] for v in measurements]
    better = sum(g is not None and g > incumbent["gain"] + plateau.EPS for g in gains)
    if not better:
        raise ValueError(f"Exhausted search for {task.id}")
    return better


def verified():
    def load(name):
        rows = (plateau.ROOT / name).read_text().splitlines()
        return [json.loads(row) for row in rows]

    tasks = sorted(k for k, t in engine.TASKS.items() if t.policy.plateau)
    controls = {r["task"]: r for r in load("search.jsonl")}
    probes = load("plateau-probes.jsonl")
    for records in [probes, load("plateaus.jsonl")]:
        if [r["task"] for r in records] != tasks:
            raise ValueError("Missing, reordered or duplicate plateau screens")
    return {
        row["task"]: audit(
            engine.TASKS[row["task"]], controls[row["task"]], row["validation"]
        )
        for row in probes
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refit",
        metavar="TASK",
        help="Refit 32 choices on two validation seeds for one plateau task",
    )
    args = parser.parse_args()
    counts = verified()
    if not args.refit:
        for task_id, n in counts.items():
            print(f"{task_id:36} {n} unused validation improvements")
        return
    if args.refit not in counts:
        parser.error("Expected a plateau task ID")
    task = engine.TASKS[args.refit]
    rows = plateau.panel(task)
    recorded = {}
    for name in ("search.jsonl", "plateau-probes.jsonl"):
        lines = (plateau.ROOT / name).read_text().splitlines()
        recorded[name] = next(r for r in map(json.loads, lines) if r["task"] == task.id)
    saved = [r["validation"] for r in recorded["search.jsonl"]["trials"]]
    saved.extend(recorded["plateau-probes.jsonl"]["validation"])
    for config, expected in zip(rows, saved, strict=True):
        actual = engine.evaluate(
            task,
            {"config": config},
            engine.VALIDATION,
            engine.public_data(task.id, "val"),
        )
        if any(actual[k] != expected[k] for k in ("parameters", "buffers")) or any(
            abs(a["score"] - b["score"]) > 1e-6
            for a, b in zip(actual["fits"], expected["fits"], strict=True)
        ):
            raise ValueError(f"Measurement mismatch for {config}")
    print(f"Reproduced {len(rows)} choices on both validation seeds for {task.id}.")


if __name__ == "__main__":
    main()
