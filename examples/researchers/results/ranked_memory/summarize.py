"""Recompute the Astra Max ranked memory results from the archived 35-task study.

Each row is an isolated six-edit path. "validation" measures the sixth program
on both validation seeds. "points" averages four held-out assessments of the
model validation chose (edit 0 is the incumbent). "sixth_program" identifies
the submitted candidate by its Instinct study digest, even when it lost.
"""

import csv
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

ARCHIVE = Path(__file__).with_name("options.csv")
METRICS = {
    "dnn": "ndcg@10",
    "gr": "ndcg@10",
    "sets": "rmse",
    "slm": "nll",
    "tabular": "rmse",
}


def read_tasks(path=ARCHIVE):
    groups = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file, strict=True):
            task = row["task"]
            suite, family, name = task.split(".")
            if suite != "discovery" or not name or row["metric"] != METRICS.get(family):
                raise ValueError(f"Invalid task or metric for {task}")
            if not (
                row["option"]
                and math.isfinite(float(row["validation"]))
                and -100 <= float(row["points"]) <= 100
                and row["selected_edit"] in ("0", "1", "2", "3", "4", "5", "6")
                and re.fullmatch("[0-9a-f]{64}", row["sixth_program"])
            ):
                raise ValueError(f"Invalid result for {task}")
            groups[task].append(row)

    if Counter(t.split(".")[1] for t in groups) != dict.fromkeys(METRICS, 7):
        raise ValueError("Expected seven tasks per family")
    if sum(map(len, groups.values())) != 108:
        raise ValueError("Expected 108 sixth options")
    for task, group in groups.items():
        group.sort(key=lambda r: int(r["rank"]))
        n = len(group)
        if not (
            2 <= n <= 5
            and all(r["rank"] == str(i) for i, r in enumerate(group, 1))
            and len({r["option"] for r in group}) == n
            and len({r["sixth_program"] for r in group}) == n
            and any(r["option"] == "backup" for r in group)
        ):
            raise ValueError(f"Incomplete or duplicate choices for {task}")
        # Only the sixth edit differs. Any path that keeps an earlier model
        # must therefore select the same edit and have the same points.
        earlier = {
            (r["selected_edit"], r["points"])
            for r in group
            if r["selected_edit"] != "6"
        }
        if len(earlier) > 1:
            raise ValueError(f"Inconsistent shared prefix for {task}")
    return groups


def outcomes(deltas):
    wins = sum(x > 0 for x in deltas)
    ties = deltas.count(0)
    return f"{wins}/{ties}/{len(deltas) - wins - ties}"


def summarize(groups):
    validation_wins = picked_wins = picks = selected = baseline_selected = 0
    candidates, plain, uniform, ranked = [], [], [], []
    for group in groups.values():
        backup = next(r for r in group if r["option"] == "backup")
        memory = [r for r in group if r["option"] != "backup"]
        direction = 1 if backup["metric"] == "ndcg@10" else -1
        plain.append(float(backup["points"]))
        baseline_selected += backup["selected_edit"] == "6"
        for r in memory:
            win = direction * (float(r["validation"]) - float(backup["validation"])) > 0
            validation_wins += win
            if r["rank"] == "1":
                picks += 1
                picked_wins += win
            selected += r["selected_edit"] == "6"
            candidates.append(float(r["points"]) - plain[-1])

        # Average within each task first. A task with four challengers has
        # the same weight as a task with only one.
        uniform.append(mean(float(r["points"]) for r in memory))
        ranked.append(float(group[0]["points"]))

    n, total = len(groups), len(candidates)
    lines = [
        f"Sixth program beat plain on validation    {validation_wins}/{total} memory, {picked_wins}/{picks} ranked memory picks",
        f"Validation selected the sixth edit        {selected}/{total} memory, {baseline_selected}/{n} plain",
        f"Memory paths vs plain (win/tie/loss)      {outcomes(candidates)}",
        "",
        "Policy               Tasks    Points    Win/tie/loss vs plain",
    ]
    for name, scores in (
        ("Plain Max", plain),
        ("Uniform memory", uniform),
        ("Ranked memory", ranked),
    ):
        changes = [a - b for a, b in zip(scores, plain, strict=True)]
        lines.append(f"{name:<20} {n:>5} {mean(scores):9.3f}    {outcomes(changes)}")
    gain = mean(ranked) - mean(plain)
    if gain > 0:
        share = (mean(uniform) - mean(plain)) / gain
        lines.append(
            f"Uniform memory retained {share:.1%} of the ranked gain over plain."
        )
    return "\n".join(lines)


if __name__ == "__main__":
    print(summarize(read_tasks()))
