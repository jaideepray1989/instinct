"""Re-evaluate frozen Discovery designs against the same two new workloads."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

from . import challenge, engine, incumbents, judge, scoring, study

ARMS = ("independent", "expanded")
ROOT = Path(__file__).parent
PROPOSALS = ROOT / "discovery/proposals.jsonl"
RESULTS = ROOT / "results/discovery-hard"


@lru_cache(maxsize=1)
def proposals():
    return incumbents.load(PROPOSALS)


def edits(key, arm):
    p = proposals()[key]
    ideas = dict(zip("ABCDE", p["ideas"], strict=True))
    ideas.update({k: p["review"][k] for k in "FG"})
    choices = "AB" if arm == "independent" else p["review"]["selected"]
    if len(choices) != 2 or len(set(choices)) != 2 or p[arm] not in choices:
        raise ValueError(f"Invalid researcher choices on {key}")
    return [({"source": p["sources"][c]}, ideas[c]) for c in choices], choices.index(
        p[arm]
    ) + 3


def validate(key):
    runs = {}
    for arm in ARMS:
        run = challenge.start(engine.TASKS[key])
        models, pick = edits(key, arm)
        for candidate, idea in models:
            row = study.attempt(run, candidate, idea)
            if "error" in row:
                raise ValueError(f"{key}: {row['error']}")
        challenge.check(run, require_edit=True)
        # The original two proposals and selection are fixed, even if the new
        # incumbent is stronger. The new test packs cannot influence selection.
        study.lock(run, pick)
        runs[arm] = run
    return runs


def evaluate(args):
    pair, root = args
    task = engine.TASKS[pair[ARMS[0]]["task"]]
    packs = [root / "pack1", root / "pack2"]
    scores = {
        arm: challenge.score(run, *packs, reviewed=True) for arm, run in pair.items()
    }
    # Fit the original starter on identical data to isolate the difficulty change.
    original = []
    for folder in packs:
        data, seeds, _ = judge.private_data(task, folder)
        v = engine.evaluate(task, {"config": task.baseline}, seeds, data)
        original.append([f["score"] for f in v["fits"]])
    return {"task": task.id, "original": original, "arms": scores}


def write(path, rows):
    with path.open("x") as f:
        for row in rows:
            print(
                json.dumps(row, allow_nan=False, separators=(",", ":")),
                file=f,
                flush=True,
            )


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def receipts(runs, packs):
    if len(set(packs)) != 2:
        raise ValueError("Expected two distinct packs")
    return {
        "challenge": challenge.RULE_ID,
        "classic": scoring.RULE_ID,
        "incumbents": judge.sha(incumbents.PANEL),
        "submissions": judge.sha(PROPOSALS),
        "packs": packs,
        "locks": study.digest([r[a]["commitment"] for r in runs for a in ARMS]),
    }


def main(root, out, workers):
    packs = [
        study.digest(json.loads((root / f"pack{i}/manifest.json").read_text()))
        for i in (1, 2)
    ]
    out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(workers, mp_context=get_context("fork")) as pool:
        write(out / "sessions.jsonl", pool.map(validate, incumbents.tasks()))
        runs = read(out / "sessions.jsonl")
        info = receipts(runs, packs)
        (out / "receipts.json").write_text(json.dumps(info, indent=2) + "\n")
        print("Frozen", info["locks"], flush=True)
        write(out / "refits.jsonl", pool.map(evaluate, ((r, root) for r in runs)))
    print("Scored", len(runs), "task pairs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--reviewed",
        action="store_true",
        required=True,
        help="I have reviewed the archived model sources for execution",
    )
    args = parser.parse_args()
    main(args.root, args.out, args.workers)
