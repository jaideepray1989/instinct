"""Compare four demand models from the Hard Discovery calibration study."""

import argparse

from benchmark.autoresearch import (
    discovery_replay,
    discovery_report,
    engine,
    incumbents,
    study,
)

TASK = "discovery.tabular.normalized-load"
# Pin the four reviewed programs. Training executes their Python in this process.
REVIEWED = "491f267537c457d56d721d2455cc6d8b18fedbca12a6c6d6dbca005f3cbf6f53"


def models():
    incumbent = incumbents.prefix(engine.TASKS[TASK])[1]["candidate"]
    sources = discovery_replay.proposals()[TASK]["sources"]
    choices = {"Incumbent": incumbent}
    for name in ("A", "B", "F"):
        choices[name] = {"source": sources[name]}
    if study.digest(choices) != REVIEWED:
        raise ValueError("Model source differs from the reviewed example")
    return choices


def train():
    task = engine.TASKS[TASK]
    validation = engine.public_data(TASK, "val")
    print("Fresh CPU validation · RMSE")
    seeds = "  ".join(f"seed {seed}" for seed in engine.VALIDATION)
    print(f"Model       Elements  {seeds}      Mean")
    for name, candidate in models().items():
        result = engine.evaluate(task, candidate, engine.VALIDATION, validation)
        size = result["parameters"] + result["buffers"]
        scores = "  ".join(f"{fit['score']:.6f}" for fit in result["fits"])
        print(f"{name:<10}  {size:8d}  {scores}  {result['score']:.6f}")


def replay():
    # The official scorer checks the original locks, refits and receipts.
    row = next(item for item in discovery_report.verified() if item["task"] == TASK)
    proposals = discovery_replay.proposals()[TASK]
    print("Archived RMSE · no training")
    for arm in discovery_replay.ARMS:
        result = row[arm]
        print(f"\n{arm.capitalize()} proposal {proposals[arm]}")
        print("Split       Incumbent  Selected     Wins")
        for label, scores, count in (
            ("Validation", result["validation"], len(engine.VALIDATION)),
            ("Pack 1", result["test"][0], len(engine.REFITS)),
            ("Pack 2", result["test"][1], len(engine.REFITS)),
        ):
            print(
                f"{label:<10}  {scores['incumbent']:9.6f}  {scores['selected']:.6f}"
                f"      {scores['wins']}/{count}"
            )
        print(
            f"points={result['points']:+.2f}  confirmed={result['confirmed']}"
            f"  supported={result['supported']}"
        )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__ + " The default replays archived scores."
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--source", action="store_true", help="print the four programs")
    modes.add_argument(
        "--train",
        action="store_true",
        help="execute the four programs on public training and validation data",
    )
    args = parser.parse_args(argv)
    if args.source:
        for name, candidate in models().items():
            print(f"# {name}\n{candidate['source']}")
    elif args.train:
        train()
    else:
        replay()


if __name__ == "__main__":
    main()
