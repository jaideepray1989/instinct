"""Run registered agents or grade saved CSVs on OpenAI's MLE-bench Lite split."""

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

# OpenAI MLE-bench 3f3a50b, experiments/splits/low.txt, LF without a final newline.
LITE_SHA256 = "590270f007fa96b4060f59f3861500159c73ca50f7f30ff6bd38303c236c799b"


def select(root, requested, excluded=None):
    split = (root / "experiments/splits/low.txt").read_text().splitlines()
    digest = hashlib.sha256("\n".join(split).encode()).hexdigest()
    if digest != LITE_SHA256:
        raise ValueError(
            f"Unexpected MLE-bench Lite split. See {Path(__file__).with_name('README.md')}"
        )
    ids = requested or excluded or []
    if len(ids) != len(set(ids)) or not set(ids) <= set(split):
        raise ValueError(
            "Specify unique competition IDs from experiments/splits/low.txt"
        )
    chosen = set(requested or split) - set(excluded or [])
    if not chosen:
        raise ValueError("Select at least one competition")
    return [task for task in split if task in chosen]


def positive(value):
    if int(value) < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return int(value)


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mlebench", required=True, type=Path, help="upstream checkout"
    )
    parser.add_argument("--agent", required=True, help="candidate ID, e.g. aide/dev")
    parser.add_argument("--baseline", help="optional second ID to compare against")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--competition", action="append", help="repeat for a subset (default: all 22)"
    )
    selection.add_argument(
        "--exclude", action="append", help="omit a development competition (repeatable)"
    )
    parser.add_argument(
        "--repeats",
        type=positive,
        default=1,
        help="independent launches per agent (default: 1)",
    )
    parser.add_argument(
        "--workers", type=positive, default=1, help="parallel competitions per launch"
    )
    parser.add_argument(
        "--container-config", type=Path, help="upstream Docker configuration"
    )
    parser.add_argument("--data-dir", type=Path, help="prepared MLE-bench datasets")
    parser.add_argument("--out", type=Path, help="new output directory")
    parser.add_argument(
        "--submissions",
        type=Path,
        metavar="DIR",
        help="skip launch and grade DIR/<id>/<repeat>/<competition>/submission.csv",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the plan without writing files or running agents",
    )
    args = parser.parse_args(argv)
    if not args.dry_run and not (args.out and args.data_dir):
        parser.error("--data-dir and --out are required unless using --dry-run")
    if args.submissions and (args.container_config or args.workers != 1):
        parser.error("container settings apply only to agent launches")
    if args.agent == args.baseline:
        parser.error("give the candidate and baseline different IDs")
    for name in (args.agent, args.baseline):
        if name is not None and not all(
            re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", part)
            for part in name.split("/")
        ):
            parser.error(f"invalid agent ID {name!r}")
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.expanduser().resolve())
    return args


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def preflight(args, tasks, jobs):
    if args.out.is_relative_to(args.data_dir):
        raise ValueError("Keep results outside the data directory")
    for task in tasks:
        folder = args.data_dir / task / "prepared"
        if not (folder / "private").is_dir() or (
            not args.submissions and not (folder / "public").is_dir()
        ):
            raise ValueError(
                f"Missing prepared data for {task}. Run mlebench prepare first."
            )
        board = args.mlebench / "mlebench/competitions" / task / "leaderboard.csv"
        with board.open("rb") as f:
            if f.read(64).startswith(b"version https://git-lfs."):
                raise ValueError(
                    f"Run git lfs pull in {args.mlebench} before benchmarking"
                )
    if args.submissions:
        for agent, repeat in jobs:
            source = args.submissions / agent / str(repeat)
            if source.resolve() != source or not source.is_dir():
                raise ValueError(f"Missing submissions directory {source}")
    elif args.container_config and not args.container_config.is_file():
        raise ValueError(f"Missing container configuration {args.container_config}")


def execute(root, cmd, log):
    with log.open("w") as f:
        process = subprocess.run(
            cmd, check=False, cwd=root, stdout=f, stderr=subprocess.STDOUT
        )
    if process.returncode:
        raise ValueError(f"Upstream command exited {process.returncode}. See {log}")


def launch(args, agent, tasks, folder):
    """Return competition -> output directory, or None for a failed container."""
    cmd = [
        sys.executable,
        "run_agent.py",
        "--agent-id",
        agent,
        "--competition-set",
        str(args.out / "competitions.txt"),
        "--data-dir",
        str(args.data_dir),
        "--n-workers",
        str(args.workers),
        "--n-seeds",
        "1",
    ]
    if args.container_config:
        cmd += ["--container-config", str(args.container_config)]
    # Upstream chooses a timestamped directory. Bind to the launch message rather
    # than the newest directory, which may belong to another experiment.
    log = folder / "runner.log"
    execute(args.mlebench, cmd, log)
    groups = re.findall(
        r"Launching run group: ([\w.-]+_run-group_[\w.-]+)\s*$",
        log.read_text(errors="replace"),
        flags=re.MULTILINE,
    )
    if len(groups) != 1:
        raise ValueError(f"Expected one MLE-bench run group in {log}")
    group = args.mlebench / "runs" / groups[0]
    metadata = json.loads((group / "metadata.json").read_text())
    write_json(folder / "metadata.json", metadata)
    sources = {}
    for run, status in metadata["runs"].items():
        task, _, suffix = run.partition("_")
        if task not in tasks or task in sources or not re.fullmatch(r"[\w-]+", suffix):
            raise ValueError(f"Unexpected or duplicate run {run}")
        sources[task] = (
            group / run / "submission" if status["success"] is True else None
        )
    if metadata["run_group"] != groups[0] or sources.keys() != set(tasks):
        raise ValueError(f"Run metadata does not cover the planned tasks in {group}")
    return sources


def collect(args, agent, repeat, tasks, folder):
    """Freeze a CSV (or an explicit miss) for each assigned competition."""
    folder.mkdir(parents=True)
    if args.submissions:
        root = args.submissions / agent / str(repeat)
        sources = {task: root / task for task in tasks}
    else:
        sources = launch(args, agent, tasks, folder)
    frozen = args.out / "submissions" / agent / str(repeat)
    frozen.mkdir(parents=True)
    failed = []
    with (folder / "submission.jsonl").open("w") as manifest:
        for task, source in sources.items():
            target = None
            if source is None:
                failed.append(task)
            elif (source / "submission.csv").is_file():
                path = source / "submission.csv"
                if path.resolve() != path:
                    raise ValueError(f"Refusing linked submission {path}")
                target = frozen / task / "submission.csv"
                target.parent.mkdir()
                shutil.copyfile(path, target)
            row = {
                "competition_id": task,
                "submission_path": str(target) if target else None,
            }
            print(json.dumps(row), file=manifest)
    return failed


def grade(args, folder, tasks, failed):
    """Use official per-competition labels, including missing and invalid submissions."""
    cmd = [
        sys.executable,
        "-m",
        "mlebench.cli",
        "grade",
        "--submission",
        str(folder / "submission.jsonl"),
        "--output-dir",
        str(folder),
        "--data-dir",
        str(args.data_dir),
    ]
    execute(args.mlebench, cmd, folder / "grade.log")
    reports = list(folder.glob("*_grading_report.json"))
    if len(reports) != 1:
        raise ValueError(f"Expected one grading report in {folder}")
    report = reports[0]
    rows = json.loads(report.read_text())["competition_reports"]
    if sorted(row["competition_id"] for row in rows) != sorted(tasks):
        raise ValueError(
            f"Grader did not return exactly one row per competition in {report}"
        )
    results = {}
    for row in rows:
        task = row["competition_id"]
        medals = [m for m in ("gold", "silver", "bronze") if row[m + "_medal"]]
        valid = row["valid_submission"]
        if (
            len(medals) > 1
            or row["any_medal"] != bool(medals)
            or (not valid and (medals or row["above_median"]))
            or (valid and (not row["submission_exists"] or task in failed))
            or (valid and (row["score"] is None or not math.isfinite(row["score"])))
        ):
            raise ValueError(f"Inconsistent grade for {task} in {report}")
        status = "valid" if valid else "invalid"
        if not row["submission_exists"]:
            status = "failed" if task in failed else "missing"
        results[task] = {
            "status": status,
            "score": row["score"],
            "medal": "".join(medals),
            "above_median": row["above_median"],
            "lower_is_better": row["is_lower_better"],
        }
    return results


def summarize(results, agents, tasks, repeats):
    summary = {"agents": {}}
    for agent in agents:
        draws = []
        for repeat in repeats:
            rows = list(results[agent, repeat].values())
            medals = sum(bool(r["medal"]) for r in rows)
            draws.append(
                {
                    "repeat": repeat,
                    "assigned": len(tasks),
                    "medals": medals,
                    **{
                        status: sum(r["status"] == status for r in rows)
                        for status in ("valid", "missing", "invalid", "failed")
                    },
                    "above_median": sum(r["above_median"] for r in rows),
                    "any_medal_pct": 100 * medals / len(tasks),
                }
            )
        rates = [d["any_medal_pct"] for d in draws]
        summary["agents"][agent] = {
            "draws": draws,
            "mean_any_medal_pct": statistics.mean(rates),
            "sem_pp": statistics.stdev(rates) / math.sqrt(len(rates))
            if len(rates) > 1
            else None,
        }
    if len(agents) == 2:
        candidate, baseline = agents
        diffs = [
            int(bool(results[candidate, i][task]["medal"]))
            - int(bool(results[baseline, i][task]["medal"]))
            for i in repeats
            for task in tasks
        ]
        summary["comparison"] = {
            "candidate": candidate,
            "baseline": baseline,
            "wins": diffs.count(1),
            "ties": diffs.count(0),
            "losses": diffs.count(-1),
            "delta_pp": 100 * statistics.mean(diffs),
        }
    return summary


def run(args):
    tasks = select(args.mlebench, args.competition, args.exclude)
    agents = [args.agent] + ([args.baseline] if args.baseline else [])
    repeats = range(1, args.repeats + 1)
    jobs = [(agent, i) for i in repeats for agent in agents]
    plan = {
        "benchmark": "MLE-bench Lite",
        "split_sha256": LITE_SHA256,
        "subset": len(tasks) != 22,
        "competitions": tasks,
        "agents": agents,
        "repeats": args.repeats,
        "attempts": len(jobs) * len(tasks),
        "mode": "grade" if args.submissions else "run",
        "workers": args.workers,
        "container_config": str(args.container_config)
        if args.container_config
        else None,
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return
    preflight(args, tasks, jobs)
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "plan.json", plan)
    (args.out / "competitions.txt").write_text("\n".join(tasks) + "\n")
    # No test scores are generated until every arm and repeat is complete.
    batches = {}
    for agent, i in jobs:
        folder = args.out / "runs" / agent / str(i)
        print(f"Collecting {agent} repeat {i} in {folder}", flush=True)
        failed = collect(args, agent, i, tasks, folder)
        batches[agent, i] = (folder, failed)
    results = {}
    for (agent, i), (folder, failed) in batches.items():
        print(f"Grading {agent} repeat {i} in {folder}", flush=True)
        results[agent, i] = grade(args, folder, tasks, failed)
    with (args.out / "results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "agent",
                "repeat",
                "competition_id",
                "status",
                "score",
                "medal",
                "above_median",
                "lower_is_better",
            ],
        )
        writer.writeheader()
        for (agent, i), rows in results.items():
            for task in tasks:
                writer.writerow(
                    dict(agent=agent, repeat=i, competition_id=task, **rows[task])
                )
    summary = {**plan, **summarize(results, agents, tasks, repeats)}
    write_json(args.out / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    if any(failed for _, failed in batches.values()):
        raise ValueError(
            f"Agent runs failed. Inspect {args.out / 'results.csv'} and upstream run logs before interpreting the scores."
        )


if __name__ == "__main__":
    try:
        run(parse_args(sys.argv[1:]))
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f"MLE-bench Lite: {exc}")
