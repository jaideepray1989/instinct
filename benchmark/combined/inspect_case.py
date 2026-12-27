"""Inspect a Combined Reflection decision using only the visible trial prefix."""

import argparse
import json

from benchmark.autoresearch import engine, plateau
from benchmark.paper_memory.experiment import code

from .protocol import PLAN, ROOT, advice, review, scope


def history(key, after, seed):
    task = engine.TASKS[key]
    if after == 4:
        return plateau.record(task)["trials"]
    with (ROOT / "results/sessions.jsonl").open() as stream:
        for item in map(json.loads, stream):
            run = item["run"]
            if (item["arm"], item["order_seed"], run["task"]) == (
                "combined",
                seed,
                key,
            ):
                return run["trials"][:after]
    raise ValueError("No matching session")


def describe(task, rows):
    diagnosis, notes = advice(task, rows)
    lines = [task.title, task.problem]
    lines.append("  ".join(k + "=" + "/".join(v) for k, v in task.choices.items()))
    for row in rows:
        cfg = code(task, row["candidate"]["config"])
        val = row["validation"]
        size = val["parameters"] + val["buffers"]
        gate = "" if row["eligible"] else " (ineligible)"
        lines.append(
            f"T{row['trial']}  {cfg}  {task.metric} {val['score']:.6f}  {size} elements{gate}"
        )
    lines.append(diagnosis)
    for tag, note in notes.items():
        lines.append(f"{tag} {note}")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "task",
        choices=sorted(t.id for t in engine.TASKS.values() if t.suite == "plateau"),
    )
    parser.add_argument(
        "--order", type=int, choices=PLAN["order_seeds"], default=PLAN["order_seeds"][0]
    )
    parser.add_argument(
        "--after", type=int, choices=PLAN["combined_reviews_after"], default=4
    )
    parser.add_argument(
        "--output", choices=("brief", "scope", "packet"), default="brief"
    )
    args = parser.parse_args()
    task = engine.TASKS[args.task]
    rows = history(task.id, args.after, args.order)
    if args.output == "brief":
        print(describe(task, rows))
    else:
        fn = scope if args.output == "scope" else review
        print(json.dumps(fn(task, rows), ensure_ascii=False, allow_nan=False))
