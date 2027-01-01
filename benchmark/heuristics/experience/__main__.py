"""Replay the five experimental memory policies on the frozen pilot."""

import argparse
from pathlib import Path

from .. import session
from ..report import table
from . import audit, report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, help="Save both panels and all per-draw outcomes"
    )
    parser.add_argument("--csv", type=Path, help="Export the 840 paired decision rows")
    parser.add_argument(
        "--write", action="store_true", help="Rebuild the results Markdown"
    )
    args = parser.parse_args(argv)
    results = audit.replay()
    for name, text in (
        ("RESULTS.md", report.render(results)),
        ("RULES.md", report.catalog_page(session.load(session.REFERENCE))),
    ):
        target = audit.HOME / name
        if args.write:
            target.write_text(text, encoding="utf8")
        elif target.read_text(encoding="utf8") != text:
            parser.error(f"Stale experimental memory report {name}")
    if args.out:
        session.save(args.out, results)
    if args.csv:
        audit.export(results, args.csv)
    for key in ("calibration", "replication"):
        print(key)
        print(table(results[key]["runs"]))


if __name__ == "__main__":
    main()
