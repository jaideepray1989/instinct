"""Rank an unscored pair or plan list from a review packet, or inspect an archive example."""

import argparse
import json
import sys

from modelgrove.memory.evidence import Challenge, rank


def demo(task):
    from benchmark.autoresearch.discovery_replay import RESULTS, proposals
    from benchmark.autoresearch.experience import records
    from modelgrove import ExperimentMemory

    from .evidence import discovery

    with (RESULTS / "sessions.jsonl").open() as stream:
        runs = [json.loads(line)["independent"] for line in stream]
    tasks = {r["task"]: r for r in runs}
    if task not in tasks:
        raise ValueError("Unknown Hard Discovery task")
    with ExperimentMemory() as db:
        checkpoint = db.ingest(
            row for run in runs for row in records(run, through=4, study_name="demo")
        )
        ideas = proposals()[task]
        packet = discovery(
            tasks[task],
            through=4,
            draft=ideas["ideas"][2:4],
            memory=db,
            study_name="demo",
            as_of=checkpoint["snapshot"],
        )
    options = [ideas["review"]["F"]] if packet["trigger"] else []
    return {"packet": packet, "alternatives": options, "review": None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--demo",
        metavar="TASK",
        help="Emit an editable packet for the named Discovery task",
    )
    args = parser.parse_args()
    try:
        if args.demo:
            result = demo(args.demo)
        else:
            data = json.load(sys.stdin)
            review = data.get("review")
            result = rank(
                data["packet"],
                data.get("alternatives", []),
                review=Challenge(**review) if review is not None else None,
            )
        print(json.dumps(result, indent=2, allow_nan=False))
    except (KeyError, ValueError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
