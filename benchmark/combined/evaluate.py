"""Freeze the three paired arms before refitting all of them on two new packs."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from benchmark.autoresearch import judge, scoring, study
from benchmark.paper_memory import evaluate as previous
from benchmark.paper_memory import retrieval
from benchmark.paper_memory.evaluate import PACKS, load_rows, require, write_rows
from benchmark.paper_memory.experiment import order

from . import history
from .protocol import PLAN, attribution, feedback, packet


def controls():
    """Validate the original control decisions without loading any test scores."""
    source = Path(PLAN["controls"])
    rows = load_rows(source)
    rc = json.loads(source.with_name("receipts.json").read_text())
    require(previous.receipts(rows, rc["packs"]) == rc, "original control receipts")
    for field in (
        "model",
        "reasoning_effort",
        "order_seeds",
        "suite",
        "starting_trials",
        "new_trials",
        "bootstrap_draws",
        "bootstrap_seed",
    ):
        require(PLAN[field] == retrieval.PLAN[field], field)
    require(PLAN["arms"] == [*retrieval.PLAN["arms"], "combined"], "arm order")
    return rows, rc


def collect(root, frozen):
    """Combine the old locks and the new agent choices, with matching task order."""
    for seed in PLAN["order_seeds"]:
        yield from (r for r in frozen if r["order_seed"] == seed)
        name = f"{seed}-combined"
        folder = root / "operator" / name
        lab = root / "participants" / name
        batch, final = [
            json.loads((folder / f"{part}.json").read_text())
            for part in ("batch", "last")
        ]
        require(
            judge.sha(lab / "worker.txt") == judge.sha(retrieval.ROOT / "worker.txt"),
            name,
        )
        require((lab / "brief.txt").read_text() == packet(seed)[0], name)
        require(
            (lab / "feedback.txt").read_text()
            == feedback([r["run"] for r in batch])[0],
            name,
        )
        for key, one, two in zip(order(seed), batch, final, strict=True):
            run = two["run"]
            require(
                run["task"] == key == one["run"]["task"]
                and one["run"]["trials"] == run["trials"][:7],
                key,
            )
            yield {
                "arm": "combined",
                "order_seed": seed,
                "batch": one["proposal"],
                "last": two["proposal"],
                "decisions": [one["decision"], two["decision"]],
                "run": run,
            }


def receipts(rows, packs, *, original=None):
    """Bind the complete validation memory and both review stages to the submission log."""
    frozen, rc = controls() if original is None else original
    require(
        set(packs) == set(PACKS)
        and len(set(packs.values())) == 2
        and set(packs.values()).isdisjoint(rc["packs"].values()),
        "pack reuse",
    )
    require([r for r in rows if r["arm"] != "combined"] == frozen, "changed control")
    require(len(rows) == 270, "number of sessions")
    packets = dict(rc["packets"])
    followups = {}
    cursor = iter(rows)
    measurements = {}
    for seed in PLAN["order_seeds"]:
        packets[f"{seed}-combined"] = study.digest(packet(seed))
        for arm in PLAN["arms"]:
            before = []
            for key in order(seed):
                item = next(cursor)
                run = item["run"]
                require(
                    (item["order_seed"], item["arm"], run["task"]) == (seed, arm, key),
                    key,
                )
                if arm == "combined":
                    previous.verify_lock(
                        item, key, arm, seed, attribution_for_history=attribution
                    )
                    # Recreate only the information available when trial 8 was proposed.
                    before.append(
                        {
                            **{
                                k: v
                                for k, v in run.items()
                                if k not in ("trials", "lock", "commitment")
                            },
                            "trials": run["trials"][:7],
                        }
                    )
                for row in run["trials"]:
                    k = (key, study.digest(row["candidate"]))
                    v = row["validation"]
                    observed = (
                        v["parameters"],
                        v["buffers"],
                        [f["score"] for f in v["fits"]],
                    )
                    require(measurements.setdefault(k, observed) == observed, k)
            if arm == "combined":
                followups[str(seed)] = study.digest(feedback(before))
    require(next(cursor, None) is None, "extra sessions")
    return {
        "plan": study.digest(PLAN),
        "control_receipts": study.digest(rc),
        "validation_history": study.digest(
            {family: history.records(family) for family in sorted(retrieval.LABELS)}
        ),
        "papers": judge.sha(retrieval.CARDS),
        "graphs": {
            family: judge.sha(retrieval.path(family))
            for family in sorted(retrieval.LABELS)
        },
        "prompt": judge.sha(retrieval.ROOT / "worker.txt"),
        "scoring": scoring.RULE_ID,
        "packets": packets,
        "feedback": followups,
        "packs": packs,
        "locks": study.digest([r["run"]["commitment"] for r in rows]),
        "submissions": study.digest(rows),
    }


def verified(folder):
    """Check all locks, reviews, paired measurements and scoring offline."""
    folder = Path(folder)
    rows = load_rows(folder / "sessions.jsonl")
    rc = json.loads((folder / "receipts.json").read_text())
    require(receipts(rows, rc["packs"]) == rc, "combined receipts")
    refits = [load_rows(folder / f"{p}.jsonl") for p in PACKS]
    matched = {}
    for item, *results in zip(rows, *refits, strict=True):
        run = item["run"]
        for pack, result in zip(PACKS, results, strict=True):
            previous.verify_refit(run, result, rc["packs"][pack])
            p = result["plateau"]
            for trial, scores in (
                (1, result["baseline"]),
                (p["incumbent"], p["incumbent_scores"]),
                (result["selected"], result["final"]),
            ):
                key = (
                    pack,
                    run["task"],
                    study.digest(run["trials"][trial - 1]["candidate"]),
                )
                observed = (result["examples"], scores)
                require(matched.setdefault(key, observed) == observed, key)
        yield item, *results


def evaluate(root, out, workers):
    if workers < 1:
        raise ValueError("Choose a positive worker count")
    original = controls()
    rows = list(collect(root, original[0]))
    packs = {
        p: study.digest(json.loads((root / p / "manifest.json").read_text()))
        for p in PACKS
    }
    rc = receipts(rows, packs, original=original)
    out.mkdir(parents=True, exist_ok=False)
    write_rows(out / "sessions.jsonl", rows)
    (out / "receipts.json").write_text(json.dumps(rc, indent=2) + "\n")
    print("Locked", len(rows), rc["locks"], flush=True)
    previous.check_replication(root)
    with ProcessPoolExecutor(workers, mp_context=get_context("fork")) as pool:
        for p in PACKS:
            write_rows(
                out / f"{p}.jsonl",
                pool.map(previous.refit, ((item["run"], root / p) for item in rows)),
            )
            print("Scored", p, flush=True)
    print("Verified", len(list(verified(out))), "sessions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    evaluate(args.root, args.out, args.workers)
