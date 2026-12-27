"""Pair plateau scores from two researchers on the same tasks and test pack."""

import argparse
import json
from collections import Counter
from math import isfinite
from pathlib import Path

from .engine import recorded_task
from .plateau import EPS


def load(path):
    scores = {}
    files = sorted(path.glob("*.json")) if path.is_dir() else [path]
    for file in files:
        row = json.loads(file.read_text(encoding="utf-8"))
        task = recorded_task(row["task"])
        if not task.policy.plateau or "plateau" not in row or not row["pack"]:
            raise ValueError(f"Expected a plateau score in {file}")
        if task.id in scores:
            raise ValueError(f"Duplicate score for {task.id}")
        row["task"] = task.id
        scores[task.id] = row
    if not scores:
        raise ValueError(f"No scores in {path}")
    return scores


def pair(left, right):
    task = left["task"]
    if left.get("assessment", {}).get("rule") != right.get("assessment", {}).get(
        "rule"
    ):
        raise ValueError("Different scoring policies")
    shared = (
        "task",
        "track",
        "metric",
        "examples",
        "pack",
        "baseline",
        "baseline_size",
    )
    start = ("incumbent", "incumbent_scores", "incumbent_size")
    a, b = left["plateau"], right["plateau"]
    if any(left[k] != right[k] for k in shared) or any(a[k] != b[k] for k in start):
        raise ValueError(f"Different workloads or incumbents for {task}")

    x, y = a["test_delta"], b["test_delta"]
    for row, value in ((left, x), (right, y)):
        if row["eligible"] != (value is not None) or (
            value is not None and not isfinite(value)
        ):
            raise ValueError(f"Invalid held-out delta for {task}")

    # A failed quality gate has no numerical size credit. Never treat it as zero.
    margin = None
    if x is None or y is None:
        winner = "tie" if x is y else "right" if x is None else "left"
    else:
        margin = x - y
        winner = "tie" if abs(margin) <= EPS else "left" if margin > 0 else "right"
    return {
        "task": task,
        "unit": "fraction_of_starter_size"
        if left["track"] == "perf"
        else left["metric"],
        "left_break": a["confirmed"],
        "right_break": b["confirmed"],
        "left_delta": x,
        "right_delta": y,
        "margin": margin,
        "winner": winner,
    }


def compare(left, right):
    if not left or left.keys() != right.keys():
        raise ValueError("Supply the same nonempty task set on both sides")
    if len({row["pack"] for group in (left, right) for row in group.values()}) != 1:
        raise ValueError("Scores must come from one test pack")
    rows = [pair(left[k], right[k]) for k in sorted(left)]
    wins = Counter(row["winner"] for row in rows)
    return {
        "tasks": len(rows),
        "left_breaks": sum(r["left_break"] for r in rows),
        "right_breaks": sum(r["right_break"] for r in rows),
        "break_disagreements": sum(r["left_break"] != r["right_break"] for r in rows),
        "left_wins": wins["left"],
        "ties": wins["tie"],
        "right_wins": wins["right"],
        "results": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for side in ("left", "right"):
        parser.add_argument(
            side, type=Path, help="Score JSON or directory of score JSON files"
        )
    args = parser.parse_args()
    try:
        result = compare(load(args.left), load(args.right))
    except (KeyError, ValueError, OSError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
