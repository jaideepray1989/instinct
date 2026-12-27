"""Broker two rounds of validation and refreshed combined evidence."""

import argparse
import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from benchmark.autoresearch import engine, plateau
from benchmark.paper_memory import experiment as base
from benchmark.paper_memory import retrieval
from benchmark.paper_memory.submit import parse

from .protocol import PLAN, attribution, feedback, packet


def prepare(root):
    retrieval.check_graphs()
    for seed in PLAN["order_seeds"]:
        name = f"{seed}-combined"
        folder = root / "participants" / name
        folder.mkdir(parents=True)
        brief, rules = packet(seed)
        (folder / "brief.txt").write_text(brief)
        (folder / "rules.json").write_text(json.dumps(rules))
        for file in ("worker.txt", "submit.py"):
            shutil.copyfile(retrieval.ROOT / file, folder / file)
        print(name, len(rules), flush=True)


def process(root, seed, pool):
    name = f"{seed}-combined"
    lab = root / "participants" / name
    folder = root / "operator" / name
    folder.mkdir(parents=True, exist_ok=True)
    first = folder / "batch.json"
    last = folder / "last.json"
    if last.exists():
        return True
    if first.exists() and not (lab / "feedback.txt").exists():
        batch = json.loads(first.read_text())
        text, rules = feedback([x["run"] for x in batch])
        base.publish(lab / "rules.json", json.dumps(rules))
        base.publish(lab / "feedback.txt", text)
    final = first.exists()
    target = last if final else first
    request = lab / target.name
    if not request.exists():
        return False
    text, rules = packet(seed)
    if (lab / "brief.txt").read_text() != text:
        raise ValueError("Changed participant packet")
    if final:
        batch = json.loads(first.read_text())
        starts = [x["run"] for x in batch]
        prior = [x["proposal"] for x in batch]
        measured, rules = feedback(starts)
        if measured != (lab / "feedback.txt").read_text():
            raise ValueError("Changed trial feedback")
    else:
        starts = [plateau.resume(engine.TASKS[k]) for k in base.order(seed)]
        prior = None
    rows = parse(
        (lab / ("final.txt" if final else "picks.txt")).read_text(), rules, prior
    )
    if rows != json.loads(request.read_text()):
        raise ValueError("Submission changed")
    decisions = [
        attribution(engine.TASKS[run["task"]], proposal, run["trials"])
        for run, proposal in zip(starts, rows, strict=True)
    ]
    print(name, target.name, "measuring", flush=True)
    runs = pool.map(base.measure, zip(starts, rows, strict=True))
    data = [
        {"run": r, "proposal": p, "decision": d}
        for r, p, d in zip(runs, rows, decisions, strict=True)
    ]
    base.publish(target, json.dumps(data, allow_nan=False))
    print(name, target.name, "complete", flush=True)
    return final


def watch(root, workers):
    with ProcessPoolExecutor(workers, mp_context=get_context("fork")) as pool:
        while True:
            done = [process(root, s, pool) for s in PLAN["order_seeds"]]
            if all(done):
                return
            time.sleep(0.5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "watch"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.root)
    else:
        watch(args.root, args.workers)
