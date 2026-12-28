"""Compare Ada, Bo and their plateau-triggered hybrid on Instinct."""

import argparse
from pathlib import Path

from . import scorecard


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    replay = commands.add_parser(
        "replay", help="summarize saved outcomes without training"
    )
    replay.add_argument(
        "csv", nargs="?", type=Path, help="defaults to the archived 240 tasks"
    )
    run = commands.add_parser(
        "run", help="train and score the trusted local policies on CPU"
    )
    selection = run.add_mutually_exclusive_group(required=True)
    selection.add_argument("--task", action="append", help="task ID (repeatable)")
    selection.add_argument("--suite", choices=scorecard.EDITS)
    selection.add_argument(
        "--all", action="store_true", help="all current trainable tasks"
    )
    run.add_argument("--workers", type=int, default=1, help="CPU worker processes")
    run.add_argument(
        "--out", type=Path, required=True, help="new folder outside the checkout"
    )
    args = parser.parse_args()
    try:
        if args.command == "replay":
            if args.csv is None:
                print("Archived comparison at afdef4d (original Search suite)")
            rows = scorecard.read_csv(args.csv or scorecard.ARCHIVE)
        else:
            # Keep replay usable without any third-party dependencies.
            from . import runner

            ids = args.task or [
                key
                for key in runner.engine.task_ids()
                if args.all or key.startswith(args.suite + ".")
            ]
            rows = runner.benchmark(ids, args.out, args.workers)
        print(scorecard.render(rows))
    except ModuleNotFoundError as error:
        parser.error(
            f"{error}. Install benchmark/autoresearch/requirements.txt for training."
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
