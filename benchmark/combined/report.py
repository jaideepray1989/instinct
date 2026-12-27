"""Reproduce every selection, displayed review and public result in the comparison."""

import argparse
import json
from pathlib import Path

from .analysis import scorecard, summarize
from .evaluate import verified
from .protocol import ROOT


def render(folder):
    sessions = list(verified(folder))
    summary = summarize(sessions)
    return {
        folder / "summary.json": json.dumps(
            summary, sort_keys=True, allow_nan=False, indent=2
        )
        + "\n",
        folder.parent / "RESULTS.md": scorecard(sessions, summary),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for path, body in render(args.results).items():
        if args.check:
            if path.read_text() != body:
                raise SystemExit(f"Stale file {path}")
        else:
            path.write_text(body)
    print(
        "Verified all three arms, both review stages and refit records for both test packs."
    )
