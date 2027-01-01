"""A CPU adapter for Instinct's scripted Ada policy. Run from the checkout root."""

import argparse
import json
import math
from pathlib import Path
from unittest.mock import patch

from .evaluate import positive, select


def search(task, choices, reason, assess, history):
    """Run one starter and seven proposals on the same training-only split."""
    from examples.researchers.policies import ada_grid

    spec = {
        "suite": "search",
        "slug": task,
        "track": "quality",
        "metric": "validation loss",
        "choices": choices,
    }
    config = {key: values[-1] for key, values in choices.items()}
    hypothesis = "Starter"
    # The policy normally reads one task-specific preference list per axis.
    # Scope these new priors to this search. The proposer itself stays unchanged.
    with patch.dict(ada_grid.HINTS, {task: (list(choices.values()), reason)}):
        for trial in range(1, 9):
            if trial > 1:
                config, hypothesis = ada_grid.propose(None, spec, history)
            loss = float(assess(config))
            if not math.isfinite(loss):
                raise ValueError(f"Non-finite validation loss for {task} trial {trial}")
            history.append(
                {
                    "trial": trial,
                    "candidate": {"config": config},
                    "hypothesis": hypothesis,
                    "validation": {"score": loss},
                }
            )
            print(f"{task} trial {trial} loss {loss:.6f}", flush=True)
    return min(history, key=lambda r: r["validation"]["score"])["candidate"]["config"]


def run(task, public, out, repeat, seed):
    from . import ada_other, ada_tabular, ada_text, ada_vision

    policy = next(
        (m for m in (ada_tabular, ada_text, ada_vision) if task in m.TASKS), ada_other
    )
    paths = [out / name / str(repeat) / task for name in ("Ada", "Initial")]
    if any(path.exists() for path in paths):
        raise FileExistsError(
            f"Use a fresh output directory for {task}, repeat {repeat}"
        )
    history = []
    receipt = {"task": task, "seed": seed, "repeat": repeat, "trials": history}

    def choose(choices, reason, assess):
        receipt["choices"] = choices
        receipt["selected"] = search(task, choices, reason, assess, history)
        return receipt["selected"]

    frames = policy.run(task, public, seed, choose)
    for path, frame in zip(paths, frames, strict=True):
        path.mkdir(parents=True)
        frame.to_csv(path / "submission.csv", index=False)
    (paths[0] / "trials.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mlebench", required=True, type=Path)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--competition", action="append", help="repeat for a subset, default all 22"
    )
    selection.add_argument(
        "--exclude", action="append", help="omit a development competition (repeatable)"
    )
    parser.add_argument("--repeats", type=positive, default=1)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args(argv)
    tasks = select(args.mlebench, args.competition, args.exclude)
    for repeat in range(1, args.repeats + 1):
        for task in tasks:
            public = args.data_dir / task / "prepared/public"
            run(task, public, args.out, repeat, args.seed + repeat - 1)


if __name__ == "__main__":
    main()
