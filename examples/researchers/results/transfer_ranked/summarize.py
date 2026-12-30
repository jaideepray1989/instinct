"""Verify the paired comparisons and print per-architecture differences without ML dependencies."""

import csv
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
FAMILIES = ("dnn", "gr", "sets", "slm", "tabular")


def read(name):
    with (HERE / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, strict=True))


def summarize():
    tasks = defaultdict(dict)
    for row in read("paired"):
        task, draw = row["task"], row["draw"]
        if draw in tasks[task] or task.split(".")[1] != row["family"]:
            raise ValueError(f"Invalid task or repeated draw on {task}")
        score = {a: float(row[a]) for a in "NMR"}
        if not all(-100 <= x <= 100 for x in score.values()):
            raise ValueError("Out-of-bounds score")
        for arm in "NM":
            if score["R"] - score[arm] != float(row["R_minus_" + arm]):
                raise ValueError(f"Wrong paired difference on {task}")
        tasks[task][draw] = score
    if len(tasks) != 35 or any(set(v) != {"1", "2", "3"} for v in tasks.values()):
        raise ValueError("Expected three distinct draws on all 35 tasks")
    reported = {r["group"]: r for r in read("families")}
    summary = {}
    for group in (*FAMILIES, "targeted", "all"):
        families = {"all": FAMILIES, "targeted": ("dnn", "gr")}.get(group, (group,))
        sample = [v for k, v in tasks.items() if k.split(".")[1] in families]
        if len(sample) != 7 * len(families):
            raise ValueError(f"Unexpected task count for {group}")
        values = {
            a: mean(mean(x[a] for x in v.values()) for v in sample) for a in "NMR"
        }
        for arm in "NM":
            changes = [mean(x["R"] - x[arm] for x in v.values()) for v in sample]
            values["R_minus_" + arm] = mean(changes)
            counts = (
                sum(d > 0 for d in changes),
                changes.count(0),
                sum(d < 0 for d in changes),
            )
            reference = tuple(
                int(reported[group][f"vs_{arm}_{k}"])
                for k in ("wins", "ties", "losses")
            )
            if counts != reference:
                raise ValueError(f"Incorrect task outcomes for {group} vs {arm}")
        if not all(
            isclose(val, float(reported[group][k]), abs_tol=1e-12)
            for k, val in values.items()
        ):
            raise ValueError(f"Incorrect mean for {group}")
        summary[group] = values
    return summary


if __name__ == "__main__":
    print("Group        Matched  Current Transfer    R − N    R − M")
    for name, values in summarize().items():
        scores = " ".join(f"{values[k]:8.3f}" for k in "NMR")
        changes = " ".join(f"{values['R_minus_' + k]:+8.3f}" for k in "NM")
        print(f"{name:11} {scores} {changes}")
