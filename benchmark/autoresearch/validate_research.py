"""Reproduce the three reference designs on a fresh evaluator-owned pack."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from . import engine, judge, require_task_assets, research, study


def tasks():
    return [
        engine.TASKS[k]
        for k in engine.task_ids()
        if engine.TASKS[k].suite in research.SUITES
    ]


def reference(task):
    """Predeclared positive controls or a complete factorial, never selected on test."""
    owner = engine.OWNERS[task.id]
    run = study.new_session(task)
    if task.suite == "diagnosis":
        evidence = owner.witness(task)
        fix = owner.repair(task)
        if any(
            count != (0 if mode == fix["adapter"] else evidence["pairs"])
            for mode, count in evidence["collisions"].items()
        ):
            raise ValueError(f"Ambiguous diagnosis on {task.id}")
        research.predict(
            run,
            owner.answer(task),
            "Oracle control using the known corruption. " + owner.rationale(task),
        )
        study.attempt(
            run,
            {"config": fix},
            "Restore the missing signal with the designated single-branch repair.",
        )
    elif task.suite == "discovery":
        study.attempt(run, {"source": owner.reference(task)}, owner.rationale(task))
    elif task.suite == "interactions":
        research.predict(
            run,
            "additive",
            "Null forecast. The two edits have independent effects on the metric scale.",
        )
        for cfg in list(task.grid())[1:]:
            study.attempt(run, {"config": cfg}, owner.rationale(task))
    else:
        raise ValueError(
            "Only Diagnosis, Discovery and Interactions have reference designs"
        )
    for row in run["trials"]:
        if "error" in row:
            raise ValueError(f"{task.id} trial {row['trial']}: {row['error']}")
    # Always publish the designated edit, including losses or null results.
    study.lock(run, None if task.suite == "interactions" else 2)
    study.check_lock(run)
    return run


def alternatives(run):
    """Separate validation-only audit of all diagnosis arms. No additional agent trials."""
    task = engine.TASKS[run["task"]]
    models = {
        row["candidate"]["config"]["adapter"]: row["validation"]
        for row in run["trials"]
    }
    for cfg in task.grid():
        if cfg["adapter"] not in models:
            models[cfg["adapter"]] = engine.evaluate(
                task,
                {"config": cfg},
                engine.VALIDATION,
                engine.public_data(task.id, "val"),
            )
    return {"task": task.id, "commitment": run["commitment"], "validation": models}


def refit(pair):
    run, pack = pair
    return judge.score(run, pack, reviewed=True)


def save(path, rows):
    with path.open("x", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
            out.flush()
            print(row["task"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--pack", required=True, type=Path, help="Fresh directory outside the checkout"
    )
    parser.add_argument(
        "--replication-pack",
        required=True,
        type=Path,
        help="Second fresh directory outside the checkout",
    )
    parser.add_argument("--workers", default=1, type=int)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Choose a positive CPU worker count")
    batch = tasks()
    require_task_assets(parser, (t.id for t in batch))
    args.out.mkdir(parents=True, exist_ok=False)
    first = judge.provision(args.pack, batch)
    second = judge.provision(args.replication_pack, batch)
    print("Pack commitment", first, flush=True)
    print("Replication commitment", second, flush=True)
    with ProcessPoolExecutor(args.workers, mp_context=get_context("fork")) as pool:
        runs = list(pool.map(reference, batch))
        save(args.out / "research-search.jsonl", runs)
        receipt = study.digest([r["commitment"] for r in runs])
        with (args.out / "research-receipts.json").open("x", encoding="utf-8") as out:
            json.dump(
                {"first_pack": first, "second_pack": second, "locks": receipt},
                out,
                indent=2,
            )
            out.write("\n")
        print("Locked all reference selections", receipt, flush=True)
        save(
            args.out / "diagnosis-ablations.jsonl",
            pool.map(
                alternatives,
                (r for r in runs if engine.TASKS[r["task"]].suite == "diagnosis"),
            ),
        )
        save(
            args.out / "research-refits.jsonl",
            pool.map(refit, ((r, args.pack) for r in runs)),
        )
        save(
            args.out / "research-replication.jsonl",
            pool.map(refit, ((r, args.replication_pack) for r in runs)),
        )


if __name__ == "__main__":
    main()
