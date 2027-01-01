"""Train, inspect and evaluate the Instinct heuristic-learning pilot."""

import argparse
import json
import secrets
from pathlib import Path

from . import report, session
from .catalog import HORIZONS, ROOT, digest, tasks
from .protocol import SETTINGS
from .scoring import score, summarize
from .validation import validate


def compare(cold, experienced):
    groups = []
    signature = None
    for count, group in enumerate((cold, experienced)):
        indices = {}
        for path in group:
            panel, state = session.restore(path)
            if signature is None:
                signature = state["panel"]
            if state["panel"] != signature or (state["count"] > 0) != bool(count):
                raise ValueError("Use one panel and cold then experienced sessions")
            if state["draw"] in indices:
                raise ValueError("Duplicate researcher draw")
            indices[state["draw"]] = (state, score(panel, state))
        if len({(s["count"], s["setting"]) for s, _ in indices.values()}) != 1:
            raise ValueError("Use the same history setting within a group")
        groups.append(indices)
    if groups[0].keys() != groups[1].keys():
        raise ValueError("Pair every draw")
    a, b = ([g[i][1] for i in sorted(g)] for g in groups)
    return {
        "draws": len(a),
        "cold": summarize(a),
        "experienced": summarize(b),
        "paired": report.contrasts(a, b),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    subs.add_parser("list", help="List the 56 targets")
    for name in ("validate", "replay"):
        command = subs.add_parser(name)
        command.add_argument("--panel", type=Path, default=session.REFERENCE)
        if name == "replay":
            command.add_argument(
                "--out", type=Path, help="Write detailed results to a new JSON file"
            )
    astra = subs.add_parser(
        "astra", help="Audit the six saved Astra Max researcher sessions"
    )
    astra.add_argument(
        "--write", action="store_true", help="Regenerate the operator report"
    )
    astra.add_argument("--out", type=Path, help="Write a new detailed JSON scorecard")
    astra.add_argument(
        "--csv", type=Path, help="Write per-target paired results to a new CSV file"
    )
    pages = subs.add_parser("pages", help="Check operator case pages or rebuild them")
    pages.add_argument("--write", action="store_true")
    build = subs.add_parser("build", help="Generate a fresh panel outside the checkout")
    build.add_argument("folder", type=Path)
    build.add_argument("--workers", type=int, default=1)
    build.add_argument(
        "--reference",
        action="store_true",
        help="Reproduce and check the public measurements",
    )
    for name in ("begin", "packet", "submit", "score"):
        c = subs.add_parser(name)
        c.add_argument("folder", type=Path)
        if name == "begin":
            c.add_argument("--panel", type=Path, required=True)
            c.add_argument("--history", type=int, choices=HORIZONS, default=0)
            c.add_argument("--setting", choices=SETTINGS, default="raw")
            c.add_argument("--draw", type=int, default=0)
        if name == "packet":
            c.add_argument("destination", type=Path)
        if name == "submit":
            c.add_argument("answers", type=Path)
        if name == "score":
            c.add_argument("--out", type=Path)
    paired = subs.add_parser(
        "compare", help="Compare locked sessions paired by draw and case"
    )
    paired.add_argument("--cold", nargs="+", required=True)
    paired.add_argument("--experienced", nargs="+", required=True)
    args = parser.parse_args(argv)
    action = args.action
    try:
        if action == "list":
            print("\n".join(tasks()))
        elif action == "validate":
            print(
                json.dumps(
                    validate(
                        session.load(args.panel),
                        release=args.panel.resolve() == session.REFERENCE,
                    ),
                    indent=2,
                )
            )
        elif action == "replay":
            results = report.benchmark(session.load(args.panel))
            if args.out:
                session.save(args.out, results)
            print(report.table(results))
        elif action == "astra":
            from . import study

            results = study.replay()
            text = study.render(results)
            path = ROOT / "results/README.md"
            if args.write:
                path.write_text(text, encoding="utf8")
            elif path.read_text(encoding="utf8") != text:
                raise ValueError("Stale Astra report")
            if args.out:
                session.save(args.out, results)
            if args.csv:
                study.write_targets(results, args.csv)
            for name, section in results.items():
                print(name)
                print(report.table(section["runs"]))
                for label, alerts in section["ceiling"]["at_least_90_percent"].items():
                    if alerts:
                        print(
                            f"Ceiling warning for {label} at 90% or higher in {', '.join(alerts)}"
                        )
        elif action == "pages":
            report.pages(session.load(session.REFERENCE), check=not args.write)
            print(
                "56 case pages and index checked"
                if not args.write
                else "56 case pages and index written"
            )
        elif action == "build":
            from .train import build as fit

            folder = session.private(args.folder)
            folder.mkdir(parents=True, exist_ok=False, mode=0o700)
            key = "pilot-release" if args.reference else secrets.token_hex(24)
            session.save(folder / "key.json", key)
            print("Draw commitment", digest(key), flush=True)
            panel = fit(key, args.workers)
            print(validate(panel, release=args.reference))
            if args.reference and panel != session.load(session.REFERENCE):
                raise ValueError("Rebuild differs from the published CPU panel")
            session.save(folder / "panel.json", panel)
        elif action == "begin":
            print(
                digest(
                    session.begin(
                        args.folder, args.panel, args.history, args.setting, args.draw
                    )
                )
            )
        elif action == "packet":
            session.export(args.folder, args.destination)
        elif action == "submit":
            print(session.submit(args.folder, session.load(args.answers)))
        elif action == "score":
            panel, state = session.restore(args.folder)
            rows = score(panel, state)
            if args.out:
                session.save(args.out, {"session": state, "scores": rows})
            print(json.dumps(summarize([rows]), indent=2))
        elif action == "compare":
            print(json.dumps(compare(args.cold, args.experienced), indent=2))
    except (OSError, ValueError, KeyError, TypeError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
