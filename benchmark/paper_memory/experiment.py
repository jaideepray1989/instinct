"""Prepare matched participant packets and broker two immutable proposal batches."""

import argparse
import json
import random
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from benchmark.autoresearch import engine, plateau, study

from .retrieval import PLAN, ROOT, attribution, check_graphs, notes
from .submit import parse


def order(seed):
    ids = sorted(t.id for t in engine.TASKS.values() if t.suite == PLAN["suite"])
    random.Random(seed).shuffle(ids)
    return ids


def code(task, config):
    return "".join(str(opts.index(config[k])) for k, opts in task.choices.items())


def decode(task, value):
    return {
        k: opts[int(i)]
        for (k, opts), i in zip(task.choices.items(), value, strict=True)
    }


def brief(task, row):
    v = row["validation"]
    key = code(task, row["candidate"]["config"])
    return f"{key}={v['score']:.7g}/{v['parameters'] + v['buffers']}" + (
        "" if row["eligible"] else "!"
    )


def packet(seed, arm):
    cases = []
    rules = []
    for ix, key in enumerate(order(seed), 1):
        t = engine.TASKS[key]
        original = plateau.record(t)
        history = original["trials"]
        axes = " ".join(k + "=" + "/".join(opts) for k, opts in t.choices.items())
        goal = "Quality" if t.track == "quality" else "Size"
        arrow = "↑" if t.metric == "ndcg@10" else "↓"
        best = history[original["lock"]["selected"] - 1]
        used = [code(t, r["candidate"]["config"]) for r in history]
        lines = [
            f"{ix:02}. {key} {goal} {t.metric}{arrow} | {axes}",
            t.problem,
            "Trials 1–4: "
            + "  ".join(brief(t, r) for r in history)
            + "  incumbent="
            + code(t, best["candidate"]["config"]),
        ]
        evidence = notes(t) if arm == "reflect" else {}
        lines.extend(f"{tag} {value}" for tag, value in evidence.items())
        cases.append("\n".join(lines))
        rules.append(
            {
                "shape": [len(v) for v in t.choices.values()],
                "used": used,
                "tags": list(evidence),
            }
        )
    return "\n\n".join(cases) + "\n", rules


def sessions():
    for seed in PLAN["order_seeds"]:
        for arm in PLAN["arms"]:
            yield seed, arm, f"{seed}-{arm}"


def prepare(root):
    check_graphs()
    for seed, arm, name in sessions():
        lab = root / "participants" / name
        lab.mkdir(parents=True)
        text, rules = packet(seed, arm)
        (lab / "brief.txt").write_text(text)
        (lab / "rules.json").write_text(json.dumps(rules))
        for file in ("worker.txt", "submit.py"):
            shutil.copyfile(ROOT / file, lab / file)
        print(name, len(text), flush=True)


def measure(args):
    run, proposal = args
    t = engine.TASKS[run["task"]]
    for value in proposal["codes"]:
        row = study.attempt(
            run,
            {"config": decode(t, value)},
            proposal["why"] + " | " + proposal["check"],
        )
        if "error" in row:
            raise ValueError((t.id, row["error"]))
    if len(run["trials"]) == engine.BUDGET:
        study.lock(run)
        study.check_lock(run)
    return run


def publish(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(data)
    temp.replace(path)


def feedback(runs):
    lines = [
        "Trials 5–7. code=validation mean/elements. ! marks a failed gate. Best includes the supplied prefix."
    ]
    for ix, run in enumerate(runs, 1):
        t = engine.TASKS[run["task"]]
        best = study.best_trial(t, run["trials"])
        lines.append(
            f"{ix:02} "
            + "  ".join(brief(t, r) for r in run["trials"][4:7])
            + "  best="
            + code(t, best["candidate"]["config"])
        )
    return "\n".join(lines) + "\n"


def process(root, seed, arm, name, pool, final):
    lab = root / "participants" / name
    entry = "last" if final else "batch"
    request = lab / (entry + ".json")
    folder = root / "operator" / name
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / (entry + ".json")
    if target.exists() or not request.exists():
        return
    text, rules = packet(seed, arm)
    if (lab / "brief.txt").read_text() != text:
        raise ValueError("Participant packet changed")
    before = json.loads((folder / "batch.json").read_text()) if final else None
    prior = [r["proposal"] for r in before] if final else None
    rows = parse(
        (lab / ("final.txt" if final else "picks.txt")).read_text(), rules, prior
    )
    if rows != json.loads(request.read_text()):
        raise ValueError("Submission differs from recorded request")
    starts = (
        [r["run"] for r in before]
        if final
        else [plateau.resume(engine.TASKS[k]) for k in order(seed)]
    )
    print(name, entry, "measuring", flush=True)
    runs = list(pool.map(measure, zip(starts, rows, strict=True)))
    results = []
    for run, proposal in zip(runs, rows, strict=True):
        decision = (
            attribution(engine.TASKS[run["task"]], proposal)
            if arm == "reflect"
            else None
        )
        results.append({"run": run, "proposal": proposal, "decision": decision})
    publish(target, json.dumps(results, allow_nan=False))
    if not final:
        publish(lab / "feedback.txt", feedback(runs))
    print(name, entry, "complete", flush=True)


def watch(root, workers):
    with ProcessPoolExecutor(workers, mp_context=get_context("fork")) as pool:
        while True:
            for seed, arm, name in sessions():
                for final in (False, True):
                    process(root, seed, arm, name, pool, final)
            if all(
                (root / "operator" / name / "last.json").exists()
                for _, _, name in sessions()
            ):
                return
            time.sleep(0.5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "watch"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.root)
    else:
        watch(args.root, args.workers)
