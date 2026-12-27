"""Run Combined Reflection at a Discovery plateau with optional learned evidence."""

import argparse
import json
from collections import defaultdict
from functools import lru_cache
from types import SimpleNamespace

from benchmark.autoresearch import challenge, study
from benchmark.autoresearch.discovery_replay import RESULTS
from benchmark.autoresearch.experience import records
from benchmark.paper_memory import retrieval
from modelgrove import ExperimentMemory, reflect

from . import protocol


@lru_cache(maxsize=7)
def _mechanisms(family):
    # Reuse existing graph mapping and one-axis donor contrasts. Width is directional.
    levels = defaultdict(list)
    for axis, value, *_ in protocol.LINKS[family]:
        if value not in levels[axis]:
            levels[axis].append(value)
    if family in ("dnn", "vision", "tabular"):
        levels["width"] = ["1", "2", "3"]
    proxy = SimpleNamespace(family=family, choices=dict(levels))
    neutral = {k: ("2" if k == "width" else "current") for k in levels}
    actions = list(protocol.actions(proxy, neutral))
    if "width" in levels:
        levels["width"] = ["narrower", "wider"]
        for a in actions:
            if a["axis"] == "width":
                a["value"] = "narrower" if a["value"] == "1" else "wider"
    return levels, [a for a in actions if a["contrasts"]]


def review(run, *, through, prior=(), memory=None, experience_study=None, as_of=None):
    """Return None after practical progress. Only pass an already released snapshot.

    prior contains (axis, value) pairs from earlier reviews in this session.
    Both the target history and any cross-task donors must stop at the last
    completed pair. Use a dedicated ledger per benchmark arm.
    """
    if (
        type(through) is not int
        or through not in (4, 6)
        or len(run["trials"]) < through
    ):
        raise ValueError("Review after a complete pair with at least two edits left")
    history = run["trials"][:through]
    task = challenge.check(dict(run, trials=history))
    previous = study.best_trial(task, history[:-2])
    valid = [r for r in history if "validation" in r]
    best = study.best_trial(task, valid)
    minimum = challenge.margin(task.metric, previous["validation"]["score"])
    if best["gain"] - previous["gain"] + 1e-12 >= minimum:
        return None
    if memory is not None:
        # Freeze once so a concurrent append cannot pass between the guard and lookup.
        as_of = memory.snapshot() if as_of is None else as_of
        donors = memory.records(study=experience_study, model=task.family, as_of=as_of)
        if any(t.step > through for t in donors):
            raise ValueError("Snapshot contains later Discovery rounds")
    levels, actions = _mechanisms(task.family)
    # Each open program is a distinct base. Probes are relative edits on that base.
    choices = {k: ["current", *vs] for k, vs in levels.items()}
    labels = [f"T{r['trial']}" for r in valid]
    choices["implementation"] = labels
    rows = []
    for label, r in zip(labels, valid):
        v = r["validation"]
        cfg = {k: "current" for k in levels}
        cfg["implementation"] = label
        rows.append(
            {
                "config": cfg,
                "score": v["score"],
                "elements": v["parameters"] + v["buffers"],
                "eligible": r["eligible"],
            }
        )
    # Prefer ideas not shown yet. Cycle only if exhausted.
    unseen = [a for a in actions if (a["axis"], a["value"]) not in prior]
    scope = {
        "choices": choices,
        "trials": rows,
        "track": "quality",
        "incumbent": valid.index(best) + 1,
        "actions": unseen or actions,
    }
    direction = "max" if task.metric == "ndcg@10" else "min"
    context = " ".join(r["hypothesis"] for r in history[2:])
    query = f"{task.title} {task.problem} {' '.join(levels)} {best['hypothesis']}"
    return reflect(
        query,
        mode="combined",
        graph=retrieval.path(task.family),
        dataset=task.id,
        model=task.family,
        metric=task.metric,
        direction=direction,
        scope=scope,
        k=2,
        context=context,
        memory=memory,
        experience_study=experience_study,
        as_of=as_of,
    )


def demo():
    """Use only previously released validation data. Never refit submitted code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=":memory:", help="Optional SQLite ledger path")
    parser.add_argument(
        "--task", help="Inspect one task from the archived independent arm"
    )
    args = parser.parse_args()
    with (RESULTS / "sessions.jsonl").open() as stream:
        runs = [json.loads(line)["independent"] for line in stream]
    pool = {r["task"]: r for r in runs}
    if args.task and args.task not in pool:
        parser.error("Unknown Discovery task")
    name = "discovery-independent"
    with ExperimentMemory(args.db) as memory:
        checkpoint = memory.ingest(
            trial for run in runs for trial in records(run, study_name=name, through=4)
        )
        for key in [args.task] if args.task else sorted(pool):
            packet = review(
                pool[key],
                through=4,
                memory=memory,
                experience_study=name,
                as_of=checkpoint["snapshot"],
            )
            if packet:
                print(
                    json.dumps(
                        {
                            "task": key,
                            "packet_id": packet["packet_id"],
                            "papers": [c["paper"] for c in packet["candidates"]],
                            "experience": packet["experience"],
                        },
                        indent=2,
                    )
                )
                return
        print("Practical progress. Skip the review.")


if __name__ == "__main__":
    demo()
