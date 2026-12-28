"""Optimize ML research harnesses. One reusable prompt and tool policy per task."""

import argparse
import json
from pathlib import Path
from statistics import mean

from . import experiment as exp
from .report import render
from .suite import CATALOG, Suite


def show_tasks():
    suite = Suite()
    print(
        f"{len(CATALOG)} harness optimization tasks, {len(suite.episodes)} underlying architecture examples"
    )
    print(f"{'Harness':<23}{'Train':>6}{'Dev':>6}{'Test':>6}{'Pilots':>8}  Objective")
    for task in CATALOG.values():
        folds = suite.examples(task)
        counts = "".join(f"{len(folds[k]):6d}" for k in ("train", "dev", "test"))
        print(f"{task.id:<23}{counts}{task.pilots:8d}  {task.goal}")


def inspect(suite, task, args, plan, traces):
    """Inspect one paired deployment, including outcomes withheld at decision time."""
    case = args.episode
    runs = traces[task.id]
    if case not in runs["starter"]:
        raise ValueError("Choose one of this harness's test example IDs from show")
    item = suite.episodes[case]
    panels = exp.measurements(suite, args.folder, exp.test_keys(traces))
    print(f"{task.id} on {case}, optimizer seed {args.seed}, {item.metric}")
    for label in ("starter", *(f"{method}-{args.seed}" for method in exp.METHODS)):
        candidate = (
            task.starter
            if label == "starter"
            else plan["runs"][task.id][label]["artifact"]
        )
        trace = runs[label][case]
        result = exp.score(suite, task, {case: trace}, panels)[case]
        print(f"\n{label}   {100 * result:.2f}/100")
        print(candidate["prompt"])
        print(candidate["tools"])
        print(f"Rank order {trace['order']}")
        for pilot in trace["calls"]:
            print(f"  pilot({pilot['index']})  {pilot['units']:+.3f} units")
        print(f"Decision {trace['output']}")
    print("\nIndependent mean measurements, 0 is the incumbent")
    for number, pack in enumerate(panels[case], 1):
        print(
            f"Pack {number}   "
            + "   ".join(f"{i}={mean(v):.5f}" for i, v in pack.items())
        )


def run(args):
    if getattr(args, "workers", 1) <= 0:
        raise ValueError("Use at least one worker")
    if args.action == "list":
        return show_tasks()
    if args.action == "show":
        task = CATALOG[args.task]
        print(
            json.dumps(
                {**task.describe(), "examples": Suite().examples(task)}, indent=2
            )
        )
        return
    if args.action == "run" and args.out.resolve().is_relative_to(
        Path(__file__).resolve().parents[2]
    ):
        raise ValueError("Use a private output directory outside the checkout")
    if args.action in ("optimize", "run"):
        plan = exp.optimize(
            args.out, [args.task] if args.task else list(CATALOG), args.workers
        )
        print(f"Frozen {len(plan['runs'])} task(s) in {args.out / 'plan.json'}")
        if args.action == "optimize":
            return
        args.folder = args.out
    if args.action in ("refit", "run"):
        exp.measure(args.folder, args.workers)
    if args.action in ("export", "score", "inspect"):
        task = CATALOG[args.task]
        suite = Suite()
        plan, traces = exp.frozen(suite, args.folder)
        if task.id not in traces:
            raise ValueError("This study does not include the requested task")
        if args.action == "inspect":
            return inspect(suite, task, args, plan, traces)
        if args.action == "export":
            if args.method == "starter":
                artifact = task.starter
            else:
                artifact = plan["runs"][task.id][f"{args.method}-{args.seed}"][
                    "artifact"
                ]
            print(json.dumps(artifact, indent=2))
            return
        artifact = json.loads(args.candidate.read_text(encoding="utf-8"))
        predictions = exp.apply(suite, task, artifact)
        panels = exp.measurements(suite, args.folder, exp.test_keys(traces))
        score = mean(exp.score(suite, task, predictions, panels).values())
        starter = mean(
            exp.score(suite, task, traces[task.id]["starter"], panels).values()
        )
        print(
            f"{task.id}  {len(predictions)} examples   {100 * score:.2f}/100  ({100 * (score - starter):+.2f} vs starter)"
        )
        return
    print(render(exp.replay(args.folder)))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, prog="python -m benchmark.harnesses"
    )
    commands = parser.add_subparsers(required=True, dest="action")
    for name, help_text in [
        ("list", "show the harness tasks and episode counts"),
        ("show", "print one task's objective, starter, allowed edits and split IDs"),
        ("export", "emit a runnable starter or fitted harness JSON"),
        ("score", "evaluate one JSON artifact on saved test panels"),
        ("inspect", "compare tools and outcomes on one test example"),
        ("replay", "audit the frozen comparison offline"),
        ("optimize", "fit both researchers and lock their harnesses"),
        ("refit", "train fresh matched test panels for a frozen plan"),
        ("run", "optimize, refit and compare"),
    ]:
        p = commands.add_parser(name, help=help_text)
        if name in ("show", "score", "export", "inspect", "optimize", "run"):
            p.add_argument(
                "--task",
                choices=CATALOG,
                required=name in ("show", "score", "export", "inspect"),
            )
        if name in ("score", "export", "inspect", "replay", "refit"):
            p.add_argument(
                "--folder", type=Path, required=name == "refit", default=exp.RESULTS
            )
        if name in ("optimize", "run"):
            p.add_argument("--out", type=Path, required=True)
        if name in ("optimize", "refit", "run"):
            p.add_argument("--workers", type=int, default=1)
        if name == "export":
            p.add_argument(
                "--method", choices=("starter", *exp.METHODS), default="starter"
            )
        if name in ("export", "inspect"):
            p.add_argument("--seed", choices=exp.SEEDS, type=int, default=exp.SEEDS[0])
        if name == "inspect":
            p.add_argument("--episode", required=True)
        if name == "score":
            p.add_argument("--candidate", type=Path, required=True)
    try:
        run(parser.parse_args())
    except (OSError, ValueError, ImportError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
