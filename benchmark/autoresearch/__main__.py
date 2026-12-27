"""Run an Instinct architecture experiment from the repository root."""

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

from .spec import CONFIGS, SUITES, canonical_name

INSTALL = "python -m pip install -r benchmark/autoresearch/requirements.txt"


def needs_search_assets(task_id):
    if task_id not in {"search.dnn.support-search", "interactions.dnn.playbook-scale"}:
        return False
    root = Path(__file__).resolve().parents[2] / "modelgrove" / "assets"
    return not all(
        (root / name).is_file() for name in ("minilm.json.gz", "source-index.json.gz")
    )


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


def discovery_feedback(run, row):
    """Display gains relative to the same opponent used in the final assessment."""
    from .challenge import margin
    from .engine import TASKS, compare

    task = TASKS[run["task"]]
    control = run["trials"][1]["validation"]
    output = dict(row, reference_trial=2, minimum=margin(task.metric, control["score"]))
    if "validation" in row:
        output.update(compare(task, control, row["validation"]))
    return output


def demo(out):
    """Exercise the public training, lock and score path without a session file."""
    from . import judge, study
    from .engine import TASKS

    if out is not None:
        if out.exists():
            raise ValueError("Refusing to overwrite an evaluation")
        out.parent.mkdir(parents=True, exist_ok=True)
    task = TASKS["search.dnn.ad-fields"]
    example = CONFIGS / "examples" / f"{task.id}.json"
    config = json.loads(example.read_text(encoding="utf-8"))
    run = study.new_session(task)
    trial = study.attempt(
        run,
        {"config": config},
        "A signed log transform should stabilize the large numeric fields.",
    )
    if "error" in trial:
        raise ValueError(trial["error"])
    study.lock(run)
    result = judge.score(run)
    assessment = result["assessment"]
    print(f"{task.id} | Raw vs signed log features | Width {config['width']}")
    print(f"Selected trial {result['selected']} by validation NLL (lower is better)")
    print(
        f"Mean test NLL: {mean(result['baseline']):.4f} -> {mean(result['final']):.4f}"
    )
    print(f"Paired wins: {assessment['quality_wins']}/{len(result['final'])}")
    print(f"confirmed={assessment['confirmed']}  supported={assessment['supported']}")
    if out is not None:
        write_new(out, result)
        print(f"Full score saved to {out}")


def cli():
    parser = argparse.ArgumentParser(
        prog="python -m benchmark.autoresearch",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"CPU setup on Linux x86-64 with Python 3.12\n{INSTALL}",
    )
    commands = parser.add_subparsers(dest="cmd", required=True)
    example = commands.add_parser(
        "demo",
        help="Train and score a public ad conversion model on CPU",
        description="Compare raw and signed log features on search.dnn.ad-fields. "
        "Lock the best trial and score it on three paired test seeds.",
    )
    example.add_argument(
        "--out",
        type=Path,
        metavar="PATH",
        help="Save the full score to a new JSON file",
    )
    commands.add_parser(
        "suites", help="Show the task counts and evaluation rules for each suite"
    )
    export = commands.add_parser("export", help="Create a clean participant packet")
    export.add_argument("task", type=canonical_name)
    export.add_argument("directory", type=Path)
    export.add_argument(
        "--plateau",
        action="store_true",
        help="Include the four recorded trials of a stalled search",
    )
    export.add_argument(
        "--classic",
        action="store_true",
        help="Discovery only. Export the original, easier starter",
    )
    listing = commands.add_parser("list", help="List architecture questions")
    listing.add_argument("--suite", type=canonical_name, choices=SUITES)
    listing.add_argument("--family", help="Filter by architecture family, such as slm")
    listing.add_argument("--track", choices=["quality", "perf"])
    for action, help_text in (
        ("show", "Print the input contract and search space"),
        ("start", "Fit the baseline in a new session"),
        ("control", "Run and lock a random search on one task"),
    ):
        p = commands.add_parser(action, help=help_text)
        p.add_argument("task", type=canonical_name)
        if action != "show":
            p.add_argument("run", type=Path)
        if action in ("start", "show"):
            p.add_argument(
                "--classic",
                action="store_true",
                help="Discovery only. Use the original, easier starter",
            )
        if action == "start":
            p.add_argument(
                "--plateau",
                action="store_true",
                help="Resume a stalled search in the plateau suite",
            )
    for action, option in (("diagnose", "cause"), ("predict", "effect")):
        cmd = commands.add_parser(
            action, help=f"Commit a predicted {option} before the first edit"
        )
        cmd.add_argument("run", type=Path)
        cmd.add_argument("--" + option, dest="choice", required=True)
        cmd.add_argument("--evidence", required=True)
    trial = commands.add_parser(
        "trial", help="Fit one proposed architecture and record validation"
    )
    trial.add_argument("run", type=Path)
    choice = trial.add_mutually_exclusive_group(required=True)
    choice.add_argument(
        "--config", type=json.loads, help="JSON object, including unchanged axes"
    )
    choice.add_argument(
        "--config-file",
        type=Path,
        metavar="PATH",
        help="Read the same architecture choices from a JSON file",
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
        "provision", help="Evaluator only. Draw private test workloads"
    )
    private.add_argument("directory", type=Path)
    private.add_argument(
        "--suite",
        choices=[name for name, policy in SUITES.items() if policy.private],
        help="Provision a single suite (default all private suites)",
    )
    score = commands.add_parser(
        "score", help="Evaluator only. Refit a frozen architecture"
    )
    score.add_argument("run", type=Path)
    score.add_argument(
        "--profile",
        action="store_true",
        help="Measure CPU inference resources against the reference model",
    )
    score.add_argument("--pack", type=Path, help="Evaluator's private test folder")
    score.add_argument(
        "--replication-pack",
        type=Path,
        help="Second fresh test pack required for hard Discovery",
    )
    score.add_argument("--out", type=Path, required=True)
    score.add_argument(
        "--commitment",
        help="Receipt recorded when locking (required for private test workloads)",
    )
    score.add_argument(
        "--allow-reviewed-code",
        action="store_true",
        help="Execute a reviewed custom model in this process",
    )
    args = parser.parse_args()
    # Help and argument parsing must work before installing the training stack.
    try:
        import fcntl

        from . import judge, research, study
        from .engine import (
            BATCH,
            BUDGET,
            MAX_PARAMETERS,
            MAX_SECONDS,
            TASKS,
            public_data,
            task_ids,
        )
    except ModuleNotFoundError as error:
        if error.name and error.name.startswith(("benchmark.", "modelgrove")):
            raise
        parser.error(
            f"AutoResearch requires the CPU environment (missing {error.name}). "
            f"On Linux x86-64 with Python 3.12, run from the checkout root:\n{INSTALL}"
        )
    if args.cmd == "demo":
        demo(args.out)
        return
    if args.cmd == "suites":
        for name, policy in SUITES.items():
            count = sum(t.suite == name for t in TASKS.values())
            evaluation = "private test pack" if policy.private else "public test split"
            if name == "discovery":
                evaluation = "strong incumbent, two private test packs"
            if policy.plateau:
                evaluation += ", optional stalled search"
            print(f"{name:10} {count:3} tasks   {policy.title} ({evaluation})")
        return
    if args.cmd == "list":
        families = sorted({t.family for t in TASKS.values()})
        if args.family is not None and args.family not in families:
            parser.error(f"Unknown family. Choose from {', '.join(families)}")
        for key in task_ids():
            t = TASKS[key]
            if all(
                getattr(args, k) in (None, getattr(t, k))
                for k in ("suite", "family", "track")
            ):
                note = (
                    " [requires full search assets]"
                    if needs_search_assets(t.id)
                    else ""
                )
                print(f"{t.id:36} {t.track:8} {t.title}{note}")
        return
    if args.cmd == "provision":
        tasks = [
            t
            for t in TASKS.values()
            if t.policy.private and args.suite in (None, t.suite)
        ]
        for task in tasks.copy():
            if needs_search_assets(task.id):
                print(f"Skipping {task.id} because the full search assets are missing.")
                tasks.remove(task)
        print("Pack commitment", judge.provision(args.directory, tasks))
        return
    if hasattr(args, "task"):
        if args.task not in TASKS:
            parser.error(
                "Unknown task. Use list to see IDs in suite.family.slug format."
            )
        if needs_search_assets(args.task):
            parser.error(
                f"{args.task} requires the full checkout with modelgrove/assets. "
                "The benchmark kit excludes retrieval data. See THIRD_PARTY.md."
            )
        task = TASKS[args.task]
        if getattr(args, "classic", False) and task.suite != "discovery":
            parser.error("--classic is only available for Discovery")
        hard = task.suite == "discovery" and not getattr(args, "classic", False)
        if getattr(args, "plateau", False) and not task.policy.plateau:
            parser.error("--plateau requires a task from the plateau suite")
    if args.cmd == "export":
        from .participant import export as write_packet

        write_packet(
            task, args.directory, include_plateau=args.plateau, classic=args.classic
        )
        return
    if args.cmd == "show":
        x, y = public_data(task.id, "train")
        info = research.instructions(task)
        if hard:
            from . import challenge

            info = challenge.description(task)
        print(
            dump(
                dict(
                    id=task.id,
                    **asdict(task),
                    baseline=task.baseline,
                    **info,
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
            elif hard:
                from . import challenge

                run = challenge.start(task)
            elif args.plateau:
                from .plateau import resume

                run = resume(task)
            else:
                run = study.new_session(task)
            write_new(args.run, run)
            if args.cmd == "start":
                first = run["trials"][0]
                print(
                    dump(
                        run["trials"]
                        if args.plateau or hard
                        else {**first, **research.instructions(task)}
                    )
                )
            else:
                print(dump(run["lock"]))
            if "commitment" in run:
                print("Commitment", run["commitment"])
            return
        run = json.loads(args.run.read_text())
        hard = "challenge" in run
        if hard:
            from . import challenge

            challenge.check(run, require_edit=args.cmd in ("lock", "score"))
            if args.cmd == "lock" and args.pick == 1:
                parser.error("Keep the incumbent or select a new edit")
        if args.cmd in ("diagnose", "predict"):
            suite = "diagnosis" if args.cmd == "diagnose" else "interactions"
            if TASKS[run["task"]].suite != suite:
                parser.error(f"{args.cmd} requires a {suite} task")
            research.predict(run, args.choice, args.evidence)
            save(args.run, run)
            print(dump(run["prediction"]))
        elif args.cmd == "trial":
            if args.config_file is not None:
                path = args.config_file
                # Only fall back for the bundled example. Always honor user files.
                if not path.exists() and path.parent.resolve() == CONFIGS / "examples":
                    path = path.with_name(canonical_name(path.name))
                args.config = json.loads(path.read_text(encoding="utf-8"))
            candidate = (
                {"source": args.reviewed_model.read_text()}
                if args.reviewed_model
                else {"config": args.config}
            )
            row = study.attempt(run, candidate, args.hypothesis)
            save(args.run, run)
            print(dump(discovery_feedback(run, row) if hard else row))
            if "error" in row:
                raise SystemExit(1)
        elif args.cmd == "lock":
            receipt = study.lock(run, args.pick)
            save(args.run, run)
            summary = run["lock"]
            if hard:
                selected = run["trials"][summary["selected"] - 1]
                feedback = discovery_feedback(run, selected)
                summary = {
                    k: summary[k]
                    for k in ("selected", "trials_used", "invalid", "validation_best")
                }
                summary.update(
                    reference_trial=2,
                    edits=len(run["trials"]) - 2,
                    gain=feedback["gain"],
                    minimum=feedback["minimum"],
                )
            print(dump(summary))
            print("Commitment", receipt)
        elif args.cmd == "score":
            task = study.check_lock(run)
            if task.policy.private and not args.commitment:
                parser.error(
                    f"The {task.suite} suite requires the lock receipt from the evaluator"
                )
            if args.commitment and args.commitment != run["commitment"]:
                parser.error("Run differs from the recorded commitment")
            if args.out.exists():
                parser.error("Refusing to overwrite an evaluation")
            if hard:
                if not args.pack or not args.replication_pack:
                    parser.error(
                        "Hard Discovery requires --pack and --replication-pack"
                    )
                result = challenge.score(
                    run,
                    args.pack,
                    args.replication_pack,
                    args.allow_reviewed_code,
                    profile=args.profile,
                )
            else:
                if args.replication_pack:
                    parser.error("--replication-pack is only for hard Discovery")
                result = judge.score(
                    run, args.pack, args.allow_reviewed_code, profile=args.profile
                )
                if task.suite == "discovery":
                    result["mode"] = "classic"
            write_new(args.out, result)
            print(dump(result))


if __name__ == "__main__":
    try:
        cli()
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(str(error)) from error
