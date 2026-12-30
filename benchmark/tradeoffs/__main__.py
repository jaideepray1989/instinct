"""Run python -m benchmark.tradeoffs --help from a checkout."""

import argparse
from pathlib import Path

from .suite import SIZES, TASKS

RESULTS = Path(__file__).with_name("results")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="action", required=True)
    commands.add_parser("list", help="show the objective pairs")
    fetch = commands.add_parser("fetch", help="download and verify the public inputs")
    fetch.add_argument("directory", type=Path)
    prep = commands.add_parser(
        "prepare", help="verify local files and prepare evaluation slates"
    )
    prep.add_argument("directory", type=Path)
    prep.add_argument("packets", type=Path)
    audit = commands.add_parser(
        "conflicts", help="measure disagreement between the two objectives"
    )
    audit.add_argument("packets", type=Path)
    for name in ("search", "score"):
        job = commands.add_parser(name)
        job.add_argument("packets", type=Path)
        job.add_argument("output", type=Path)
        job.add_argument("--workers", type=int, default=1)
        if name == "score":
            job.add_argument("--commitment", required=True)
    replay = commands.add_parser(
        "replay", help="verify locks and report the saved study offline"
    )
    replay.add_argument("directory", nargs="?", type=Path, default=RESULTS)
    replay.add_argument(
        "--task",
        choices=[t.name for t in TASKS],
        help="show both outcomes at each priority",
    )
    args = p.parse_args()
    if args.action == "list":
        for task in TASKS:
            size, k = SIZES[task.domain]
            print(f"{task.name:<36} NDCG@{k} of {size}")
    elif args.action == "fetch":
        from .data import sources

        sources(args.directory, fetch=True)
    elif args.action == "prepare":
        from .data import prepare

        prepare(args.directory, args.packets)
    elif args.action == "conflicts":
        from .groups import conflicts

        print(conflicts(args.packets))
    elif args.action == "search":
        from .experiment import search

        search(args.packets, args.output, args.workers)
    elif args.action == "score":
        from .experiment import score

        score(args.packets, args.output, args.workers, args.commitment)
    else:
        from .report import replay

        print(replay(args.directory, args.task))


if __name__ == "__main__":
    main()
