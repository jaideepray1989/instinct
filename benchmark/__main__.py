"""Run or inspect an Instinct ML architecture benchmark from a checkout or kit."""

import argparse
import json
from pathlib import Path

from .autoresearch import catalog, results_card
from .autoresearch.results_card import quantity
from .autoresearch.spec import SUITES


def _selection(parser, *, required):
    group = parser.add_mutually_exclusive_group(required=required)
    group.add_argument("--task", action="append", help="one task ID, repeatable")
    group.add_argument("--suite", choices=SUITES)
    group.add_argument("--sample", action="store_true", help="two tasks per suite")
    group.add_argument(
        "--all", action="store_true", help="all current architecture tasks"
    )


def main():
    parser = argparse.ArgumentParser(prog="python -m benchmark", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list", help="list current tasks and budgets offline")
    _selection(listing, required=False)
    listing.add_argument("--json", action="store_true")
    showing = commands.add_parser(
        "show", help="read a task brief and locate its case page"
    )
    showing.add_argument("task", help="ID from the task list")
    showing.add_argument("--json", action="store_true")
    replay = commands.add_parser(
        "replay", help="check a result and summarize paired outcomes offline"
    )
    source = replay.add_mutually_exclusive_group()
    source.add_argument(
        "file", type=Path, nargs="?", help="result file (default: full recorded run)"
    )
    source.add_argument(
        "--sample", action="store_true", help="replay the 12-task sample"
    )
    replay.add_argument(
        "--html", type=Path, help="write a standalone viewer to a new HTML file"
    )
    replay.add_argument(
        "--verify",
        action="store_true",
        help="rescore measurements with the CPU dependencies",
    )
    replay.add_argument(
        "--require-all",
        action="store_true",
        help="reject subsets of the current catalog",
    )
    replay.add_argument(
        "--sha256", help="require this previously recorded result digest"
    )
    replay.add_argument(
        "--json", action="store_true", help="print machine-readable aggregates"
    )
    run = commands.add_parser(
        "run", help="train and score paired local researchers on CPU"
    )
    _selection(run, required=True)
    run.add_argument(
        "--out",
        type=Path,
        required=True,
        help="new evaluator folder outside the checkout",
    )
    run.add_argument("--workers", type=int, default=1)
    run.add_argument(
        "--agent", type=Path, help="trusted local Python researcher to compare with Ada"
    )
    run.add_argument(
        "--allow-reviewed-code",
        action="store_true",
        help="allow execution of the reviewed agent and its model code",
    )
    args = parser.parse_args()
    try:
        index = catalog.read()
        if args.command == "show":
            (key,) = catalog.select(index, tasks=[args.task])
            spec = index["tasks"][key]
            brief = catalog.describe(index, key)
            if args.json:
                print(json.dumps({"id": key, **brief, **spec}, indent=2))
                return
            print(brief["title"])
            print(key, "·", spec["track"], "·", spec["metric"])
            print(
                f"{quantity(spec['prefix'], 'supplied trial')} + {spec['edits']} edits · "
                f"{quantity(spec['workloads'], 'workload')} × {spec['refits']} refits"
            )
            print()
            print(brief["problem"])
            print()
            print("Evaluator page (includes answers)", brief["page"])
            return
        if args.command == "replay":
            path = args.file or (
                results_card.EXAMPLE if args.sample else results_card.FULL
            )
            card = results_card.read(path, verify=args.verify)
            if args.require_all and card["results"].keys() != index["tasks"].keys():
                parser.error("Expected all current tasks, got a subset")
            if args.sha256 and card["sha256"] != args.sha256:
                parser.error("Result differs from the expected digest")
            if args.html:
                from .autoresearch import explorer

                explorer.write(card, args.html)
            if args.json:
                print(json.dumps(results_card.summary(card), indent=2, allow_nan=False))
                return
            print(
                "Rescored paired measurements"
                if args.verify
                else "Replaying saved outcomes without training"
            )
        else:
            keys = catalog.select(
                index, tasks=args.task, suite=args.suite, sample=args.sample
            )
            if args.command == "list":
                tasks = {k: index["tasks"][k] for k in keys}
                if args.json:
                    print(json.dumps(tasks, indent=2))
                    return
                print(
                    f"{quantity(len(keys), 'architecture task')} · {sum(x['edits'] for x in tasks.values())} edits per researcher"
                )
                print(
                    f"{'Task':<48} {'Track':<9} {'Metric':<10} Edits   Workloads × refits"
                )
                for k, t in tasks.items():
                    print(
                        f"{k:<48} {t['track']:<9} {t['metric']:<10} {t['edits']:<7} {t['workloads']} × {t['refits']}"
                    )
                return
            if args.agent and not args.allow_reviewed_code:
                parser.error(
                    "--agent runs Python locally. Review it and its models before passing --allow-reviewed-code."
                )
            from .autoresearch import rounds

            card = rounds.execute(
                keys,
                args.out,
                args.workers,
                agent=args.agent,
                reviewed=args.allow_reviewed_code,
            )
            print(f"Result written to {args.out / 'result.json'}")
        print(results_card.render(card))
        print("Result SHA-256", card["sha256"])
    except BrokenPipeError:
        return
    except ModuleNotFoundError as error:
        parser.error(
            f"{error}. For training or rescoring install benchmark/autoresearch/requirements.txt"
        )
    except (ValueError, KeyError, OSError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
