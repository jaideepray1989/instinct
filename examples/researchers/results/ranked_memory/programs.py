"""Print an archived sixth option after verifying its study digest.

The archive holds the independent sixth drafts and the opening partner of
each blend. Use the public incumbent for residuals. Do not execute the output
without reviewing it first. No archived program is run by this inspector.
"""

import argparse
import json
import sys
from pathlib import Path

from benchmark.autoresearch import challenge, engine, study
from examples.researchers import ranked_blocks, reserve

from .summarize import read_tasks


def options(task_id):
    rows = read_tasks()[task_id]
    drafts = json.loads(
        Path(__file__).with_name("drafts.json").read_text(encoding="utf-8")
    )[task_id]
    blocks = {block.card: block for block in ranked_blocks.BLOCKS[task_id]}
    task = engine.TASKS[task_id]
    incumbent = challenge.start(task)["trials"][1]["candidate"]
    state = {"family": task.family, "leader": incumbent}
    programs = {}
    for row in rows:
        name = row["option"]
        if name == "backup":
            source = drafts[name]
        else:
            card, mode = name.split(".")
            partner = drafts[name] if mode == "blend" else None
            source = reserve.compose(state, blocks[card], mode, partner=partner)
        if study.digest({"source": source}) != row["sixth_program"]:
            raise ValueError(f"Changed sixth program for {task_id} / {name}")
        programs[name] = source
    return programs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=sorted(read_tasks()), metavar="TASK")
    parser.add_argument("option", nargs="?", help="Omit to list options in rank order")
    args = parser.parse_args()
    pool = options(args.task)
    if args.option is None:
        print(*pool, sep="\n")
    elif args.option not in pool:
        parser.error(f"Expected one of {', '.join(pool)}")
    else:
        sys.stdout.write(pool[args.option])


if __name__ == "__main__":
    main()
