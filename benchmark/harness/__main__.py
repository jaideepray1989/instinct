"""Optimize and evaluate the prompt and tool policy of an architecture researcher."""

import argparse
from pathlib import Path

from . import experiment, policy, ranking, report


def inspect(plan, rows, key, seed, cache):
    """Print the actual two calls from each harness, including the discarded probes."""
    if key not in rows:
        raise ValueError(f"Task is outside this run: {key}")
    tasks, orders = ranking.load(cache)
    task = tasks[key]
    fold = next(
        f for f in plan["folds"] if f["family"] == task.family and f["seed"] == seed
    )
    print(f"{key}  {task.metric}  {task.track}  order {seed}")
    print(f"Incumbent pilot score {task.base.scores[0]:.6g}, {task.base.size} elements")
    for i, opt in enumerate(task.options, 1):
        print(f"  {i}. {opt.description} ({opt.size} elements)")
    _, _, ids = experiment.split(tasks, task.family, seed)
    runs = next(
        log for k, log in experiment.replay_stream(ids, tasks, orders) if k == key
    )
    gepa = policy.decode(fold["gepa"])
    runs["gepa"] = {"candidate": gepa, "trace": policy.execute(task, orders[key], gepa)}
    for stage, name in [
        ("base", "base"),
        ("gepa", "gepa"),
        ("inv1", None),
        ("dom1", None),
        ("agg1", "harness2"),
    ]:
        run = runs[stage]
        agent = run["candidate"]
        trace = run["trace"]
        print(f"\n{report.NAMES[name] if name else 'Harness² ' + stage}")
        print(agent["prompt"])
        print(agent["tools"])
        calls = " -> ".join(
            f"probe({c['index']}) = {c['score']:.6g}" for c in trace["calls"]
        )
        result = f"  confirmed={bool(rows[key][f'{name}-{seed}'])}" if name else ""
        print(f"{calls} -> lock {trace['pick'] or 'incumbent'}{result}")


def main():
    parser = argparse.ArgumentParser(
        prog="python -m benchmark.harness", description=__doc__
    )
    commands = parser.add_subparsers(dest="action", required=True)
    for action, description in [
        ("replay", "audit the saved comparison without ML packages"),
        ("inspect", "trace a saved task through GEPA and Harness²"),
        ("optimize", "run both optimizers and freeze decisions"),
        ("refit", "score an existing frozen plan using fresh CPU refits"),
        ("run", "optimize, lock, refit and report"),
        ("export", "write blind Luna ranking prompts in batches of 12"),
        ("collect", "validate Luna responses and build a fresh ranking cache"),
    ]:
        p = commands.add_parser(action, help=description)
        if action in ("replay", "inspect"):
            p.add_argument("--folder", type=Path, default=report.RESULTS)
        elif action == "refit":
            p.add_argument("--folder", type=Path, required=True)
        else:
            p.add_argument("--out", type=Path, required=True)
        if action in ("optimize", "run"):
            p.add_argument(
                "--family", help="test a single held-out family, e.g. tabular"
            )
        if action in ("export", "collect"):
            p.add_argument(
                "--current",
                action="store_true",
                help="use the recalibrated architecture tasks for fresh refits",
            )
        if action == "collect":
            p.add_argument("--responses", type=Path, required=True)
        if action in ("run", "optimize", "refit"):
            p.add_argument("--workers", type=int, default=1)
        if action == "inspect":
            p.add_argument("--task", required=True)
            p.add_argument(
                "--seed",
                choices=experiment.SEEDS,
                default=experiment.SEEDS[0],
                type=int,
            )
        if action == "replay":
            p.add_argument(
                "--csv",
                type=Path,
                help="export the per-task decisions to a new CSV file",
            )
        if action not in ("export", "collect"):
            p.add_argument("--cache", type=Path, default=ranking.CACHE)
    args = parser.parse_args()
    try:
        if getattr(args, "workers", 1) < 1:
            parser.error("workers must be positive")
        if args.action == "export":
            ranking.export(args.out, current=args.current)
            return
        if args.action == "collect":
            ranking.collect(args.responses, args.out, current=args.current)
            return
        if args.action in ("optimize", "run"):
            experiment.fit(args.out, args.workers, args.family, args.cache)
            print(f"Frozen plan in {args.out / 'plan.json'}")
            if args.action == "optimize":
                return
            args.folder = args.out
        if args.action in ("refit", "run"):
            print(
                "Fitting locked choices and their incumbents on matched seeds",
                flush=True,
            )
            experiment.score(args.folder, args.workers, args.cache)
        plan, picks, rows = report.load(args.folder, args.cache)
        if args.action == "replay" and args.csv:
            with args.csv.open("x", encoding="utf-8", newline="") as stream:
                stream.write(report.paired_csv(plan, picks, rows))
        if args.action == "inspect":
            inspect(plan, rows, args.task, args.seed, args.cache)
        else:
            print(report.render(plan, rows))
    except ModuleNotFoundError as error:
        parser.error(f"{error}. See benchmark/harness/README.md for installation.")
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
