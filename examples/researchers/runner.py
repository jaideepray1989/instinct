"""Run the trusted example policies locally. Never load unreviewed agent code here."""

import json
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import partial
from pathlib import Path

from benchmark.autoresearch import (
    challenge,
    engine,
    factorial,
    judge,
    participant,
    plateau,
    research,
    study,
)

from . import scorecard
from .policies import ada_grid, ada_invent, bo_grid, bo_invent
from .router import Router

GRID = {"Ada": ada_grid, "Bo": bo_grid}
DISCOVERY = {"Ada": ada_invent, "Bo": bo_invent}


def save(path, data):
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def experiment(arm, task, packet, metadata, start):
    """Use a private copy of the same starting session for each researcher."""
    run = deepcopy(start)
    history = deepcopy(run["trials"])
    discovery = task.suite == "discovery"
    if discovery:
        # Only the second model (the incumbent) is exposed in the Discovery packet.
        history[0]["candidate"] = {}
    policies = DISCOVERY if discovery else GRID
    router = Router(arm, history)
    if task.suite in {"diagnosis", "interactions"}:
        prediction = policies[router.agent].predict(
            packet, deepcopy(metadata), deepcopy(history)
        )
        research.predict(run, *prediction)

    limit = len(research.ARMS) if task.suite == "interactions" else engine.BUDGET
    while len(history) < limit:
        agent, view = router.next(task.suite, history)
        design, hypothesis = policies[agent].propose(
            packet, deepcopy(metadata), deepcopy(view)
        )
        candidate = {"source" if discovery else "config": design}
        row = study.attempt(run, candidate, hypothesis)
        router.observe(row)
        history.append(deepcopy(row))

    if discovery:
        challenge.check(run, require_edit=True)
    study.lock(run)
    study.check_lock(run)
    return run, router.record()


def train(task_id, *, out):
    task = engine.TASKS[task_id]
    folder = out / task_id
    packet = folder / "packet"
    participant.export(task, packet, include_plateau=task.policy.plateau)
    metadata = json.loads((packet / "task.json").read_text(encoding="utf-8"))
    if task.suite == "discovery":
        start = challenge.start(task)
    elif task.policy.plateau:
        start = plateau.resume(task)
    else:
        start = study.new_session(task)

    runs, routes = {}, {}
    for arm in scorecard.ARMS:
        runs[arm], routes[arm] = experiment(arm, task, packet, metadata, start)
        save(folder / f"{arm}.json", runs[arm])
    save(folder / "routes.json", routes)
    return task_id, runs, routes


def score(batch, *, out):
    # Use the in-memory locks returned by train. Files on disk are for inspection.
    task_id, runs, routes = batch
    scores = {}
    for arm, run in runs.items():
        task = study.check_lock(run)
        if task.suite == "discovery":
            # The only source generators in this example are the two reviewed modules.
            result = challenge.score(
                run, out / "private", out / "replica", reviewed=True
            )
        elif task.suite == "interactions":
            result = factorial.score(run, out / "private", out / "replica")
        else:
            result = judge.score(run, out / "private")
        save(out / task_id / f"{arm}.score.json", result)
        scores[arm] = result
    return scorecard.make_row(task_id, runs, scores, routes)


def benchmark(task_ids, out: Path, workers=1):
    """Freeze every selection before the first held-out refit."""
    if not task_ids or len(set(task_ids)) != len(task_ids):
        raise ValueError("Choose at least one task and list each task only once")
    for key in task_ids:
        if key not in engine.TASKS:
            raise ValueError(f"Unknown task: {key}")
    if workers < 1:
        raise ValueError("Use a positive worker count")
    out = out.expanduser().resolve()
    if out.is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("Choose an output directory outside the checkout")
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    print(f"Writing local results to {out}", flush=True)
    tasks = [engine.TASKS[key] for key in task_ids]
    private = [t for t in tasks if t.policy.private]
    replicated = [t for t in tasks if t.suite in ("discovery", "interactions")]
    packs = {}
    if private:
        packs["private"] = judge.provision(out / "private", private)
    if replicated:
        packs["replica"] = judge.provision(out / "replica", replicated)
    save(out / "packs.json", packs)

    with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
        locked = []
        for batch in pool.map(partial(train, out=out), task_ids):
            locked.append(batch)
            print(f"Locked {len(locked)}/{len(tasks)} {batch[0]}", flush=True)
        receipts = {
            key: {arm: run["commitment"] for arm, run in runs.items()}
            for key, runs, _ in locked
        }
        save(out / "receipts.json", receipts)
        rows = []
        for row in pool.map(partial(score, out=out), locked):
            rows.append(row)
            print(f"Scored {len(rows)}/{len(tasks)} {row['task_id']}", flush=True)
    scorecard.write_csv(out / "paired.csv", rows)
    return rows
