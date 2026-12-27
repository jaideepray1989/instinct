"""Re-run the nonadaptive control. The evaluator owns the output directory."""

import argparse
import json
from pathlib import Path

from .engine import TASKS
from .judge import score
from .study import control


def save(path, rows):
    with path.open("x", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
            print(row["task"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--version", type=int, choices=[2, 3, 4])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    print("Searching on validation only")
    runs = [
        control(TASKS[key])
        for key in sorted(TASKS)
        if args.version in (None, TASKS[key].version)
    ]
    save(args.out / "search.jsonl", runs)
    print(f"Refitting after all {len(runs)} selections are frozen")
    save(args.out / "refits.jsonl", (score(r, args.pack) for r in runs))


if __name__ == "__main__":
    main()
