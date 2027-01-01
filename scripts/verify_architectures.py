"""Run one CPU starter fit per task, export packets and exercise all six scoring paths."""

import json
import math
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from benchmark.autoresearch import (
    challenge,
    engine,
    factorial,
    judge,
    participant,
    plateau,
    study,
    validate_research,
)

# Group the three grid suites for presentation. Keep the six CLI suite names.
GROUPS = {
    "Architecture search": {"search": 20, "transfer": 50, "plateau": 30},
    "Diagnosis": {"diagnosis": 50},
    "Hard Discovery": {"discovery": 50},
    "Interactions": {"interactions": 40},
}
EXAMPLES = (
    "search.dnn.support-search",
    "transfer.gr.cross-store",
    "plateau.slm.statement",
    "diagnosis.dnn.probe-244f47",
    "discovery.sets.peak-load",
    "interactions.dnn.playbook-scale",
)


def validate_task(task, pack, packet):
    candidate = {"config": task.baseline}
    validation = engine.public_data(task.id, "val")
    trial = engine.fit(task, candidate, engine.VALIDATION[0], validation)
    if not math.isfinite(trial["score"]):
        raise ValueError(f"Non-finite validation score on {task.id}")
    if task.policy.private:
        held_out, seeds, _ = judge.private_data(task, pack)
        if len(set(seeds)) != judge.refit_count(task):
            raise ValueError(f"Missing paired refits on {task.id}")
    else:
        held_out = engine.public_data(task.id, "test")
    for x, y in (engine.public_data(task.id, "train"), validation, held_out):
        if (
            len(x) != len(y)
            or not len(y)
            or not (x.isfinite().all() and y.isfinite().all())
        ):
            raise ValueError(f"Invalid workload for {task.id}")
    participant.export(task, packet, include_plateau=task.policy.plateau)
    expected = {"model.py", "task.json", "data.npz", "TASK.md"}
    if {p.name for p in packet.iterdir()} != expected:
        raise ValueError(f"Unexpected packet contents for {task.id}")
    compile((packet / "model.py").read_bytes(), "model.py", "exec")
    if json.loads((packet / "task.json").read_bytes())["id"] != task.id:
        raise ValueError(f"Packet ID mismatch for {task.id}")


def score_example(task, pack, replica):
    """Use only checked-in operator controls and fresh evaluator workloads."""
    if task.suite in {"diagnosis", "interactions"}:
        run = validate_research.reference(task)
    elif task.suite == "discovery":
        run = challenge.start(task)
        owner = engine.OWNERS[task.id]
        study.attempt(run, {"source": owner.reference(task)}, owner.rationale(task))
        study.lock(run)
    else:
        run = plateau.resume(task) if task.policy.plateau else study.new_session(task)
        previous = [r["candidate"] for r in run["trials"]]
        edit = next(
            {"config": cfg} for cfg in task.grid() if {"config": cfg} not in previous
        )
        study.attempt(run, edit, "Test the first untried grid configuration.")
        study.lock(run)
    if any("error" in row for row in run["trials"]):
        raise ValueError(f"Invalid trial on {task.id}")
    if task.suite == "discovery":
        judge.provision(replica, [task])
        result = challenge.score(run, pack, replica, reviewed=True)
        scores = [row["final"] for row in result["packs"]]
        if len(scores) != 2:
            raise ValueError("Missing Discovery replication")
    elif task.suite == "interactions":
        judge.provision(replica, [task])
        result = factorial.score(run, pack, replica)
        scores = [result["final"], result["replication"]["final"]]
        if "reason" not in result["interactions"]:
            raise ValueError("Missing replicated interaction verdict")
    else:
        result = judge.score(run, pack)
        scores = [result["final"]]
        if task.suite in {"diagnosis", "plateau"} and task.suite not in result:
            raise ValueError(f"Missing suite-specific assessment for {task.id}")
    count = judge.refit_count(task)
    if any(len(row) != count or not all(map(math.isfinite, row)) for row in scores):
        raise ValueError(f"Incomplete paired evaluation for {task.id}")
    print(
        f"Scored {task.id} on {len(scores)} workload(s) with {count} paired seeds",
        flush=True,
    )


def main():
    torch.set_num_threads(1)
    counts = Counter(t.suite for t in engine.TASKS.values())
    expected = {key: n for group in GROUPS.values() for key, n in group.items()}
    if counts != expected or Counter(
        engine.TASKS[k].suite for k in EXAMPLES
    ) != dict.fromkeys(expected, 1):
        raise ValueError("Inconsistent suite coverage")
    with TemporaryDirectory(prefix="instinct-check-") as tmp:
        root = Path(tmp)
        pack = root / "private"
        judge.provision(pack)
        for group, suites in GROUPS.items():
            for task in engine.TASKS.values():
                if task.suite in suites:
                    validate_task(task, pack, root / "packets" / task.id)
            print(
                f"{group} passed {sum(suites.values())} starter fits and exports",
                flush=True,
            )
        for key in EXAMPLES:
            score_example(engine.TASKS[key], pack, root / "replication" / key)


if __name__ == "__main__":
    main()
