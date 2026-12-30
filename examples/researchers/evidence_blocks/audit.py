"""Check admission on recorded public plans and probe every code path without fitting."""

import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path

from core.memory.records import encode

from .. import agent, expanded_ranked, reserve
from . import PINS, implementations, prepare, probe


def check(value, message):
    if not value:
        raise ValueError(message)


def probe_all():
    from benchmark.autoresearch import challenge, engine

    from .. import agent_run

    seen = set()
    for key in agent_run.burst_tasks():
        task = engine.TASKS[key]
        if task.family not in ("dnn", "gr"):
            continue
        state, _ = agent_run._state(challenge.start(task), ["incumbent"], [])
        for block in implementations(task.family, state["input"]):
            seen.add(block.name)
            for mode in ("direct", "residual"):
                source = reserve.compose(state, block, mode)
                result = probe(task, source)
                yield {
                    "task": key,
                    "mechanism": block.name,
                    "mode": mode,
                    "program": agent.program_key(source),
                    "elements": result["parameters"] + result["buffers"],
                    "gradient": result["contrast_gradient"],
                    "max_error": result["permutation_error"],
                }
    check(seen == set(PINS), "Unexpected pin set")


def replay(root):
    """Stop at the adaptation request. Ignore every archive program and score."""
    from benchmark.autoresearch import challenge, engine

    from .. import agent_run

    def load(path):
        return json.loads((root / path).read_text(encoding="utf-8"))

    for draw in (1, 2, 3):
        recall = load(f"replies/recallS{draw}.json")
        reflect = load(f"replies/reflectS{draw}.json")
        questions = load(f"views/recallS{draw}.json")
        reviews = load(f"views/reflectS{draw}.json")
        for family in ("dnn", "gr"):
            tasks = load(f"views/{draw}/{family}.json")
            expected = {k for k in agent_run.burst_tasks() if k.split(".")[1] == family}
            check({f"discovery.{family}.{s}" for s in tasks} == expected, "Coverage")
            for slug in sorted(tasks):
                key = f"discovery.{family}.{slug}"
                row = tasks[slug]
                state, _ = agent_run._state(
                    challenge.start(engine.TASKS[key]),
                    ["incumbent"],
                    [],
                    diagnostics=True,
                )
                # Do not execute any architecture in the external archive.
                drafts = [
                    dict(row["independent"][r], source=f"# {r}")
                    for r in ("fixed_lead", "replaceable_backup")
                ]
                yield admission(
                    key, state, drafts, draw, questions, reviews, recall, reflect
                )


def admission(key, state, drafts, draw, questions, reviews, recall, reflect):
    from benchmark.autoresearch import engine

    stages = []
    menu = []

    def reader(request):
        if "directory" in request:
            stages.append("recall")
            check(request["questions"]["q"] == questions["questions"][key], "Question")
            for field in ("snapshot", "directory", "instructions"):
                check(request[field] == questions[field], field)
            return {"q": recall[key]}
        stages.append("reflect")
        check(request["cases"]["q"] == reviews["cases"][key], "Evidence")
        return {"q": reflect[key]}

    def abstain(request):
        check(request["stage"] == "adapt", "Unexpected approval")
        for options in request["branches"].values():
            menu.extend(options)
        return {}

    bank = prepare(
        engine.TASKS[key],
        state,
        drafts,
        memory=expanded_ranked.memory(reader),
        decide=abstain,
    )
    check(stages == ["recall", "reflect"], "Incomplete replay")
    records = bank.trace["reflection"]["evidence"]
    supported = sorted(menu)
    check(supported == bank.trace["available_mechanisms"], "Admission mismatch")
    for name in supported:
        check(sha256(encode(records[name]).encode()).hexdigest() == PINS[name], "Pin")
    return {
        "task": key,
        "draw": draw,
        "recalled": " ".join(recall[key]),
        "retained": " ".join(records),
        "available": " ".join(supported),
        "count": len(supported),
    }


def save(path, records):
    rows = list(records)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(path.name, len(rows))
    return rows


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--signal-study", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    save(args.out / "probes.csv", probe_all())
    if args.signal_study:
        rows = save(args.out / "admission.csv", replay(args.signal_study))
        for family in ("dnn", "gr"):
            subset = [row for row in rows if row["task"].split(".")[1] == family]
            print(family, sum(bool(row["count"]) for row in subset), "of", len(subset))


if __name__ == "__main__":
    main()
