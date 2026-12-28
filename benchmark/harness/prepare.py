"""Recreate discovery.csv from Ada's public validation fits, never from test data."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from examples.researchers.policies import ada_invent

from . import data


def _measure(key):
    # Import CPU dependencies only when training the checked-in policy.
    from benchmark.autoresearch import challenge, engine, study

    task = engine.TASKS[key]
    run = challenge.start(task)
    metadata = {"family": task.family, "slug": task.slug, "metric": task.metric}
    for _ in range(6):
        source, why = ada_invent.propose(None, metadata, run["trials"])
        row = study.attempt(run, {"source": source}, why)
        if "error" in row:
            raise ValueError(f"{key} trial {row['trial']}: {row['error']}")
    challenge.check(run, require_edit=True)
    study.lock(run)
    return run


def collect(locks=None):
    """Validate each source against the template. Imported JSON is never executed."""
    metrics = {row["task"]: row["metric"] for row in data._read("research-refits")}
    rows = []
    for entry in data._read("discovery-hard/sessions"):
        start = entry["independent"]
        key = start["task"]
        if locks is None:
            run = _measure(key)
        else:
            run = json.loads((locks / f"{key}.json").read_text(encoding="utf-8"))
        trials = run["trials"]
        if (
            run.pop("commitment") != data.digest(run)
            or run["task"] != key
            or len(trials) != 8
            or trials[:2] != start["trials"][:2]
            or run["lock"]["invalid"]
        ):
            raise ValueError(f"Unexpected Discovery session for {key}")
        _, family, slug = key.split(".")
        metadata = {"family": family, "slug": slug, "metric": metrics[key]}
        for i, row in enumerate(trials[2:], 3):
            source, why = ada_invent.propose(None, metadata, trials[: i - 1])
            if (
                row["trial"] != i
                or row["candidate"] != {"source": source}
                or row["hypothesis"] != why
            ):
                raise ValueError(f"Ada proposal mismatch for {key}, trial {i}")
            option = data._option(row)
            sha = hashlib.sha256(source.encode()).hexdigest()
            rows.append((key, i, sha, option.size, *option.scores))
    if len({(r[0], r[2]) for r in rows}) != 6 * data.COUNTS["discovery"]:
        raise ValueError("Expected six distinct Ada models per Discovery task")
    return sorted(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="new CSV path")
    parser.add_argument(
        "--locks",
        type=Path,
        help="read a directory of Ada lock files named <task_id>.json instead of training",
    )
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output file")
    rows = collect(args.locks)
    with args.out.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(data.COLUMNS)
        writer.writerows(rows)
    print(f"Wrote {len(rows)} Discovery models to {args.out}")


if __name__ == "__main__":
    main()
