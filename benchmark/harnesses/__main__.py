"""Optimize research and tool-use harnesses. One reusable prompt and tool policy per task."""

import argparse
import json
from functools import partial
from pathlib import Path
from statistics import mean

from . import experiment as exp
from .oss import suite as oss
from .oss.hard import contracts, decoding
from .oss.hard import suite as hard
from .oss.resilience import suite as resilience
from .report import LABELS, render
from .suite import CATALOG, Suite

TRACKS = ("architecture", "oss")
PANELS = {"resilience": resilience, "hard": hard, "standard": oss}
DEFAULT_OSS = "resilience"
ALL_TASKS = {**CATALOG, **oss.CATALOG}


def show_tasks(track, panel):
    suite = Suite() if track == "architecture" else panel.Suite()
    print(f"{track} · {len(suite.catalog)} harnesses · {len(suite.episodes)} examples")
    budget = "Pilots" if track == "architecture" else "LM calls"
    print(f"{'Harness':<23}{'Train':>6}{'Dev':>6}{'Test':>6}{budget:>10}  Objective")
    for task in suite.catalog.values():
        folds = suite.examples(task)
        counts = "".join(f"{len(folds[k]):6d}" for k in ("train", "dev", "test"))
        limit = (
            task.pilots
            if track == "architecture"
            else task.describe()["model_call_limit"]
        )
        print(f"{task.id:<23}{counts}{limit:10d}  {task.goal}")


def _inspect_runs(task, seed, plan, runs):
    yield LABELS["starter"], task.starter, runs["starter"]
    for method in exp.METHODS:
        label = f"{method}-{seed}"
        yield label, plan["runs"][task.id][label]["artifact"], runs[label]


def inspect_tools(suite, task, args, plan, traces):
    key = args.episode
    if key not in traces[task.id]["starter"]:
        raise ValueError("Choose a test ID from show")
    row = suite.episodes[key]
    print(row["question"])
    for i, tool in enumerate(row["tools"], 1):
        print(f"{i}. {tool['name']}")
    if isinstance(suite, (hard.Suite, resilience.Suite)):
        print(contracts.RULES[task.id])
        if isinstance(suite, resilience.Suite):
            print(resilience.events.COMMON, resilience.events.RULES[task.id])
            print("Reservation", json.dumps(suite.states[key][0], ensure_ascii=False))
            print("Changes", json.dumps(suite.updates[key], ensure_ascii=False))
            print("Dispatch", json.dumps(suite.states[key][1], ensure_ascii=False))
        else:
            print(json.dumps(suite.states[key], ensure_ascii=False))
    for label, candidate, run in _inspect_runs(task, args.seed, plan, traces[task.id]):
        trace = run[key]
        print(f"\n{label}   {suite.score({key: trace})[key]:.0f}/1")
        print(candidate["prompt"])
        print(candidate["tools"])
        if isinstance(suite, (hard.Suite, resilience.Suite)):
            raw = suite.raw_replies[key][trace["calls"][0]["prompt"]]
            _, edits = decoding.normalize(task.id, raw)
            if edits:
                print("Raw response", json.dumps(raw, ensure_ascii=False))
                print("Normalized", ", ".join(edits))
        if isinstance(suite, resilience.Suite):
            prompt = trace["calls"][1]["prompt"]
            print("Follow-up", resilience.protocol.GUIDANCE[prompt])
            print(
                "Raw update response",
                json.dumps(suite.followups[key][prompt], ensure_ascii=False),
            )
        print(json.dumps(trace, ensure_ascii=False))
        if isinstance(suite, resilience.Suite):
            details = resilience.grade(row, suite.states[key], trace)
            print("Checks", json.dumps(details))
            if details["decision"]:
                print(
                    "Expected plans",
                    [
                        contracts.expected(task.id, s, trace["output"]["decision"])
                        for s in suite.states[key]
                    ],
                )
        elif isinstance(suite, hard.Suite):
            details = hard.judge.grade(row, suite.states[key], trace)
            if details["semantic"]:
                print(
                    "Expected plan",
                    contracts.expected(
                        task.id, suite.states[key], trace["output"]["decision"]
                    ),
                )
            else:
                print("Incorrect source decision")
    print("Reference", json.dumps(row["target"], ensure_ascii=False))


def inspect(suite, task, args, plan, traces):
    """Inspect one paired deployment, including outcomes withheld at decision time."""
    case = args.episode
    runs = traces[task.id]
    if case not in runs["starter"]:
        raise ValueError("Choose one of this harness's test example IDs from show")
    item = suite.episodes[case]
    panels = exp.measurements(suite, args.folder, exp.test_keys(traces))
    print(f"{task.id} on {case}, optimizer seed {args.seed}, {item.metric}")
    for label, candidate, run in _inspect_runs(task, args.seed, plan, runs):
        trace = run[case]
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
    task_id = getattr(args, "task", None)
    track = getattr(args, "track", None)
    if task_id:
        implied = "oss" if task_id in oss.CATALOG else "architecture"
        if track and track != implied:
            raise ValueError("Task does not belong to that track")
        track = implied
    difficulty = getattr(args, "difficulty", None)
    panel = PANELS[difficulty or DEFAULT_OSS]
    if difficulty and track == "architecture":
        raise ValueError("--difficulty applies to OSS tool use only")
    if difficulty and not track:
        track = "oss"
    if args.action == "list":
        if not track:
            print(f"{len(ALL_TASKS)} harness optimization tasks")
        for key in [track] if track else TRACKS:
            show_tasks(key, panel)
        return
    folder = getattr(args, "folder", None)
    if args.action == "replay" and folder and not track:
        runs = json.loads((folder / "plan.json").read_text(encoding="utf-8"))["runs"]
        track = "oss" if runs.keys() <= oss.CATALOG.keys() else "architecture"
    cache = getattr(args, "cache", None)
    initial_cache = getattr(args, "initial_cache", None)
    if initial_cache and (
        (track != "oss" and args.action != "headroom")
        or panel is not resilience
        or not cache
    ):
        raise ValueError("--initial-cache requires a matching resilience --cache")
    options = {}
    if cache:
        options["cache"] = cache
    if initial_cache:
        options["initial_cache"] = initial_cache
    if args.action == "headroom":
        suite = panel.Suite(**options)
        print(
            f"Development only · {suite.model} · exhaustive diagnostic outside optimizer budgets"
        )
        print(
            f"{'Harness':<22} {LABELS['starter']:>12} {'Best':>9} {'Distinct correctness patterns':>31}"
        )
        for name, n, start, best, count in oss.headroom(suite):
            print(f"{name:<22} {start:>9}/{n:<2} {best:>6}/{n:<2} {count:>31}")
        return
    if cache and not track and args.action == "replay":
        raise ValueError("Choose a track when replaying with a custom cache")
    if args.action == "replay" and not track:
        print("Architecture research")
        print(render(exp.replay()))
        print(f"\nOSS tool use · {DEFAULT_OSS}")
        suite = panel.Suite()
        print(render(panel.replay(suite=suite), model=suite.model))
        return
    track = track or "architecture"
    is_oss = track == "oss"
    suite_type = panel.Suite if is_oss else Suite
    catalog = suite_type.catalog
    make_suite = partial(suite_type, **options) if options else suite_type
    if not folder:
        args.folder = panel.RESULTS if is_oss else exp.RESULTS
    if args.action == "show":
        task = catalog[args.task]
        fields = task.describe()
        # Only rename the display field. The saved plan hashes task.describe().
        fields["unoptimized"] = fields.pop("starter")
        if is_oss and panel in (hard, resilience):
            fields["gateway_rule"] = contracts.RULES[task.id]
        if is_oss and panel is resilience:
            fields["updates"] = (
                resilience.events.COMMON + " " + resilience.events.RULES[task.id]
            )
            fields["followup_prompts"] = dict(
                zip(task.variants["prompt"], resilience.protocol.GUIDANCE, strict=True)
            )
        fields["examples"] = make_suite().examples(task)
        print(json.dumps(fields, indent=2))
        return
    if (
        args.action == "run"
        and not is_oss
        and args.out.resolve().is_relative_to(Path(__file__).resolve().parents[2])
    ):
        raise ValueError("Use a private output directory outside the checkout")
    if args.action in ("optimize", "run"):
        plan = exp.optimize(
            args.out,
            [args.task] if args.task else list(catalog),
            args.workers,
            suite_type=make_suite,
        )
        print(f"Frozen {len(plan['runs'])} task(s) in {args.out / 'plan.json'}")
        if args.action == "optimize":
            return
        args.folder = args.out
    if args.action in ("refit", "run") and not is_oss:
        exp.measure(args.folder, args.workers, suite=make_suite())
    if args.action in ("export", "score", "inspect"):
        task = catalog[args.task]
        suite = make_suite()
        plan, traces = exp.frozen(suite, args.folder)
        if task.id not in traces:
            raise ValueError("This study does not include the requested task")
        if args.action == "inspect":
            inspector = inspect_tools if is_oss else inspect
            return inspector(suite, task, args, plan, traces)
        if args.action == "export":
            if args.method == "unoptimized":
                artifact = task.starter
            else:
                artifact = plan["runs"][task.id][f"{args.method}-{args.seed}"][
                    "artifact"
                ]
            print(json.dumps(artifact, indent=2))
            return
        artifact = json.loads(args.candidate.read_text(encoding="utf-8"))
        predictions = exp.apply(suite, task, artifact)
        if is_oss:
            evaluate = suite.score
        else:
            panels = exp.measurements(suite, args.folder, exp.test_keys(traces))
            evaluate = partial(exp.score, suite, task, panels=panels)
        score = mean(evaluate(predictions).values())
        baseline = mean(evaluate(traces[task.id]["starter"]).values())
        print(
            f"{task.id}  {len(predictions)} examples   {100 * score:.2f}/100  ({100 * (score - baseline):+.2f} vs unoptimized)"
        )
        return
    if is_oss:
        suite = make_suite()
        print(f"OSS tool use · {difficulty or DEFAULT_OSS}")
        print(render(panel.replay(args.folder, suite), model=suite.model))
    else:
        print(render(exp.replay(args.folder, suite=make_suite())))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, prog="python -m benchmark.harnesses"
    )
    commands = parser.add_subparsers(required=True, dest="action")
    for name, help_text in [
        ("list", "show the harness tasks and episode counts"),
        ("headroom", "compare all OSS policies on development examples only"),
        (
            "show",
            "print one task's objective, unoptimized harness, allowed edits and split IDs",
        ),
        ("export", "emit an unoptimized or fitted harness as JSON"),
        ("score", "evaluate one JSON artifact on saved test panels"),
        ("inspect", "compare tools and outcomes on one test example"),
        ("replay", "audit the frozen comparison offline"),
        ("optimize", "fit both researchers and lock their harnesses"),
        ("refit", "train fresh matched test panels for a frozen plan"),
        ("run", "optimize, refit and compare"),
    ]:
        p = commands.add_parser(name, help=help_text)
        if name != "refit":
            p.add_argument(
                "--difficulty",
                choices=PANELS,
                help="OSS only. Defaults to resilience. Use hard for a single plan or standard for decisions alone.",
            )
        if name in ("list", "run", "optimize", "replay"):
            p.add_argument(
                "--track",
                choices=TRACKS,
                help="Defaults to both for list/replay and architecture for run/optimize",
            )
        if name not in ("list", "show"):
            p.add_argument(
                "--cache", type=Path, help="Architecture rankings or OSS response cache"
            )
        if name not in ("list", "refit", "show"):
            p.add_argument(
                "--initial-cache",
                type=Path,
                help="Resilience only. Hard responses paired with the follow-up cache",
            )
        if name in ("show", "score", "export", "inspect", "optimize", "run"):
            p.add_argument(
                "--task",
                choices=ALL_TASKS,
                required=name in ("show", "score", "export", "inspect"),
            )
        if name in ("score", "export", "inspect", "replay", "refit"):
            p.add_argument("--folder", type=Path, required=name == "refit")
        if name in ("optimize", "run"):
            p.add_argument("--out", type=Path, required=True)
        if name in ("optimize", "refit", "run"):
            p.add_argument("--workers", type=int, default=1)
        if name == "export":
            p.add_argument(
                "--method",
                type=lambda value: "unoptimized" if value == "starter" else value,
                choices=("unoptimized", *exp.METHODS),
                default="unoptimized",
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
