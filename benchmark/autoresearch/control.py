"""Re-run the nonadaptive control. The evaluator owns the output directory."""

import argparse
import json
from pathlib import Path

from . import require_task_assets
from .baselines import SUITES
from .engine import TASKS, task_ids
from .judge import score
from .spec import canonical_name
from .study import control


def save(path, rows):
    with path.open("x", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
            print(row["task"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pack", type=Path, help="Required for private test workloads")
    parser.add_argument(
        "--suite",
        type=canonical_name,
        choices=SUITES,
        help="Run one suite (default all three grid suites)",
    )
    args = parser.parse_args()
    tasks = [
        TASKS[key]
        for key in task_ids()
        if TASKS[key].suite in SUITES and args.suite in (None, TASKS[key].suite)
    ]
    require_task_assets(parser, (t.id for t in tasks))
    if args.pack is None and any(t.policy.private for t in tasks):
        parser.error("Supply --pack for private tests or use --suite search")
    args.out.mkdir(parents=True, exist_ok=False)
    print("Searching on validation only")
    runs = [control(t) for t in tasks]
    save(args.out / "search.jsonl", runs)
    print(f"Refitting after all {len(runs)} selections are frozen")
    save(args.out / "refits.jsonl", (score(r, args.pack) for r in runs))


if __name__ == "__main__":
    main()
