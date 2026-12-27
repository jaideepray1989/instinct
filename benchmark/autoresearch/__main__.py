"""Run an Instinct architecture experiment from the repository root."""

import argparse
import fcntl
import json
import os
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import judge, study
from .engine import BATCH, BUDGET, MAX_PARAMETERS, MAX_SECONDS, TASKS, public_data


def dump(obj):
    return json.dumps(obj, indent=2, allow_nan=False) + "\n"


def write_new(path, obj):
    with path.open("x", encoding="utf-8") as f:
        f.write(dump(obj))


def save(path, obj):
    with NamedTemporaryFile(
        mode="w", dir=path.parent, delete=False, encoding="utf-8"
    ) as f:
        f.write(dump(obj))
    os.replace(f.name, path)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    export = commands.add_parser("export", help="Create a clean participant packet")
    export.add_argument("task")
    export.add_argument("directory", type=Path)
    export.add_argument(
        "--plateau", action="store_true", help="Include the four V4 development trials"
    )
    listing = commands.add_parser("list", help="List architecture questions")
    listing.add_argument("--version", type=int, choices=[2, 3, 4])
    listing.add_argument("--family")
    listing.add_argument("--track", choices=["quality", "perf"])
    for action, help_text in (
        ("show", "Print the input contract and search space"),
        ("start", "Fit the baseline in a new session"),
        ("control", "Run and lock a random eight-trial control"),
    ):
        p = commands.add_parser(action, help=help_text)
        p.add_argument("task")
        if action != "show":
            p.add_argument("run", type=Path)
        if action == "start":
            p.add_argument(
                "--plateau",
                action="store_true",
                help="Resume a V4 history with four trials left",
            )
    trial = commands.add_parser(
        "trial", help="Fit one proposed architecture and record validation"
    )
    trial.add_argument("run", type=Path)
    choice = trial.add_mutually_exclusive_group(required=True)
    choice.add_argument(
        "--config", type=json.loads, help="JSON object, including unchanged axes"
    )
    choice.add_argument(
        "--reviewed-model",
        type=Path,
        help="Trusted Python file defining build(task). Executes local code.",
    )
    trial.add_argument("--hypothesis", required=True)
    lock = commands.add_parser(
        "lock", help="Freeze an eligible trial before final evaluation"
    )
    lock.add_argument("run", type=Path)
    lock.add_argument(
        "--pick", type=int, help="Defaults to the best eligible validation trial"
    )
    private = commands.add_parser(
        "provision", help="Evaluator only. Draw private V3 and V4 workloads"
    )
    private.add_argument("directory", type=Path)
    private.add_argument(
        "--version",
        type=int,
        choices=[3, 4],
        help="Provision only one edition (default both)",
    )
    score = commands.add_parser(
        "score", help="Evaluator only. Refit a frozen architecture"
    )
    score.add_argument("run", type=Path)
    score.add_argument("--pack", type=Path, help="Private V3 or V4 folder")
    score.add_argument("--out", type=Path, required=True)
    score.add_argument(
        "--commitment",
        help="Receipt recorded by the evaluator when locking (required in V3 and V4)",
    )
    score.add_argument(
        "--allow-reviewed-code",
        action="store_true",
        help="Execute a reviewed custom model in this process",
    )
    args = parser.parse_args()
    if args.cmd == "list":
        for t in sorted(TASKS.values(), key=lambda t: t.id):
            if all(
                getattr(args, k) in (None, getattr(t, k))
                for k in ("version", "family", "track")
            ):
                print(f"{t.id:36} {t.track:8} {t.title}")
        return
    if args.cmd == "provision":
        tasks = [t for t in TASKS.values() if args.version in (None, t.version)]
        print("Pack commitment", judge.provision(args.directory, tasks))
        return
    if hasattr(args, "task"):
        if args.task not in TASKS:
            parser.error("Unknown task. Use list to see available IDs.")
        task = TASKS[args.task]
    if args.cmd == "export":
        from .participant import export as write_packet

        write_packet(task, args.directory, include_plateau=args.plateau)
        return
    if args.cmd == "show":
        x, y = public_data(task.id, "train")
        print(
            dump(
                dict(
                    id=task.id,
                    **asdict(task),
                    baseline=task.baseline,
                    train_shape=list(x.shape),
                    input_dtype=str(x.dtype),
                    target_shape=list(y.shape),
                    budget=BUDGET,
                    batch=BATCH,
                    max_elements=MAX_PARAMETERS,
                    cpu_seconds=MAX_SECONDS,
                )
            )
        )
        return
    args.run.parent.mkdir(parents=True, exist_ok=True)
    with (args.run.parent / (args.run.name + ".mutex")).open("a") as mutex:
        fcntl.flock(mutex, fcntl.LOCK_EX)
        if args.cmd in ("start", "control"):
            if args.run.exists():
                parser.error("Use a fresh run path")
            if args.cmd == "control":
                run = study.control(task)
            elif args.plateau:
                from .plateau import resume

                run = resume(task)
            else:
                run = study.new_session(task)
            write_new(args.run, run)
            if args.cmd == "start":
                print(dump(run["trials"] if args.plateau else run["trials"][0]))
            else:
                print(dump(run["lock"]))
            if "commitment" in run:
                print("Commitment", run["commitment"])
            return
        run = json.loads(args.run.read_text())
        if args.cmd == "trial":
            candidate = (
                {"source": args.reviewed_model.read_text()}
                if args.reviewed_model
                else {"config": args.config}
            )
            row = study.attempt(run, candidate, args.hypothesis)
            save(args.run, run)
            print(dump(row))
            if "error" in row:
                raise SystemExit(1)
        elif args.cmd == "lock":
            receipt = study.lock(run, args.pick)
            save(args.run, run)
            print(dump(run["lock"]))
            print("Commitment", receipt)
        elif args.cmd == "score":
            task = study.check_lock(run)
            if task.version >= 3 and not args.commitment:
                parser.error(
                    f"V{task.version} requires the lock receipt from the evaluator"
                )
            if args.commitment and args.commitment != run["commitment"]:
                parser.error("Run differs from the recorded commitment")
            if args.out.exists():
                parser.error("Refusing to overwrite an evaluation")
            result = judge.score(run, args.pack, args.allow_reviewed_code)
            write_new(args.out, result)
            print(dump(result))


if __name__ == "__main__":
    try:
        cli()
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(str(error)) from error
