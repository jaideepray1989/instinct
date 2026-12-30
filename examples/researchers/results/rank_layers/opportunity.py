"""Bound the gains possible by changing only the archived sixth-edit vote.

Use public validation only. Bounds assume foreknowledge of the recorded fits,
so they describe available programs, not scores of a deployable researcher.
"""

import csv
from itertools import product
from pathlib import Path
from statistics import mean

from . import verify

TOLERANCE = 1e-12
DRAWS = (1, 2, 3)


def counts(deltas):
    return (
        sum(d > TOLERANCE for d in deltas),
        sum(abs(d) <= TOLERANCE for d in deltas),
        sum(d < -TOLERANCE for d in deltas),
    )


def bounds(menu):
    values = [float(row["retained"]) for row in menu.values()]
    (picked,) = (float(row["retained"]) for row in menu.values() if row["voted"] == "1")
    return min(values), picked, max(values)


def opportunities(options):
    """Pair each memory menu with the same Max draw and common prefix."""
    menus = verify.validate(options)
    rows = []
    for arm, task, draw in product("XL", verify.TASKS, DRAWS):
        _, control, control_best = bounds(menus[task, draw, "N"])
        floor, picked, best = bounds(menus[task, draw, arm])
        # Decompose the actual advantage into menu quality and missed gains.
        menu_gap = best - control_best
        voter_gap = (control_best - control) - (best - picked)
        verify.require(
            abs(picked - control - menu_gap - voter_gap) <= TOLERANCE,
            "Inconsistent vote decomposition",
        )
        rows.append(
            {
                "arm": arm,
                "task": task,
                "draw": draw,
                "max_vote": control,
                "max_best": control_best,
                "floor": floor,
                "vote": picked,
                "best": best,
                "swing": best - floor,
                "missed": best - picked,
                "actual_gap": picked - control,
                "upper_vs_vote": best - control,
                "menu_gap": menu_gap,
                "voter_gap": voter_gap,
            }
        )
    return rows


def aggregate(rows):
    """Average paired gaps before classifying a task as a win, tie or loss."""
    tasks = []
    for arm, task in product("XL", verify.TASKS):
        group = [r for r in rows if (r["arm"], r["task"]) == (arm, task)]
        verify.require(
            sorted(r["draw"] for r in group) == list(DRAWS), "Incomplete draws"
        )
        task_mean = {
            k: mean(r[k] for r in group)
            for k in group[0]
            if k not in ("arm", "task", "draw")
        }
        tasks.append({"arm": arm, "task": task, **task_mean})
    for row in tasks:
        others = [
            r for r in tasks if r["arm"] == row["arm"] and r["task"] != row["task"]
        ]
        for k in ("actual_gap", "upper_vs_vote", "menu_gap"):
            row["omit_" + k] = mean(r[k] for r in others)
    return tasks


def subset(data, arm, group):
    return [
        r for r in data if r["arm"] == arm and group in ("all", r["task"].split(".")[1])
    ]


def summarize(rows, tasks):
    for arm, group in product("XL", ("all", "dnn", "gr")):
        draws = subset(rows, arm, group)
        chosen = subset(tasks, arm, group)
        for comparison in ("actual_gap", "upper_vs_vote", "menu_gap"):
            deltas = [r[comparison] for r in chosen]
            wins, ties, losses = counts(deltas)
            by_draw = [r[comparison] for r in draws]
            dw, dt, dl = counts(by_draw)
            yield {
                "arm": arm,
                "family": group,
                "comparison": comparison,
                "delta": mean(deltas),
                "task_wins": wins,
                "task_ties": ties,
                "task_losses": losses,
                "draw_wins": dw,
                "draw_ties": dt,
                "draw_losses": dl,
                "min_omission": min(
                    (sum(deltas) - d) / (len(deltas) - 1) for d in deltas
                ),
                "max_omission": max(
                    (sum(deltas) - d) / (len(deltas) - 1) for d in deltas
                ),
                "menus_with_choice_effect": sum(r["swing"] > TOLERANCE for r in draws),
                "menus_with_missed_gain": sum(r["missed"] > TOLERANCE for r in draws),
            }


def calculate():
    verify.verify()
    rows = opportunities(verify.load("options"))
    tasks = aggregate(rows)
    return {
        "draw_bounds": rows,
        "task_bounds": tasks,
        "menu_bounds": list(summarize(rows, tasks)),
    }


def export(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, rows in calculate().items():
        with (folder / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    export(parser.parse_args().output)
