"""Build the fixed Discovery starting models from validation data only."""

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from statistics import mean

from . import discovery, engine, study
from .spec import CONFIGS

ROOT = Path(__file__).parent
PANEL = ROOT / "results/discovery-incumbents.jsonl"
CANDIDATES = ROOT / "discovery/candidates.jsonl"
RULES = json.loads((CONFIGS / "discovery.json").read_text())
SEEDS = tuple(RULES["selection_seeds"])
if (
    not SEEDS
    or len(set(SEEDS)) != len(SEEDS)
    or set(SEEDS).intersection(engine.VALIDATION)
):
    raise ValueError("Selection and validation seeds must be distinct")


def tasks():
    return sorted(t.id for t in engine.TASKS.values() if t.suite == "discovery")


def load(path):
    data = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["task"] in data:
            raise ValueError("Duplicate Discovery task")
        data[row["task"]] = row
    if sorted(data) != tasks():
        raise ValueError("Expected every Discovery task exactly once")
    return data


@lru_cache(maxsize=1)
def candidates():
    return load(CANDIDATES)


def designs(task):
    entry = candidates()[task.id]
    return {
        "reference": (discovery.reference(task), discovery.rationale(task)),
        "independent": (entry["source"], entry["hypothesis"]),
    }


def choose(task, starter, models):
    # The released incumbent must improve on the original public starter.
    # Break ties by smaller size, then name. No test or researcher scores enter.
    eligible = []
    for name, record in models.items():
        v = record["validation"]
        if engine.compare(task, starter, v)["quality_gain"] > 0:
            score = record["selection"]["score"]
            objective = -score if task.metric == "ndcg@10" else score
            eligible.append((objective, v["parameters"] + v["buffers"], name))
    if not eligible:
        raise ValueError(f"No stronger validation baseline for {task.id}")
    return min(eligible)[2]


def measure(key):
    task = engine.TASKS[key]
    run = study.new_session(task)
    v = engine.public_data(key, "val")
    models = {}
    for name, (source, hypothesis) in designs(task).items():
        candidate = {"source": source}
        row = study.attempt(run, candidate, hypothesis)
        if "error" in row:
            raise ValueError(f"{key} {name}: {row['error']}")
        models[name] = {
            "source_id": study.digest(source),
            "validation": row["validation"],
            "selection": engine.evaluate(task, candidate, SEEDS, v),
        }
    starter = run["trials"][0]
    winner = choose(task, starter["validation"], models)
    return {
        "task": key,
        "protocol": run["protocol"],
        "starter": starter,
        "models": models,
        "winner": winner,
    }


def check_fit(v, seeds):
    fits = v["fits"]
    if not (
        [f["seed"] for f in fits] == list(seeds)
        and v["score"] == mean(f["score"] for f in fits)
        and 0
        < v["parameters"]
        <= v["parameters"] + v["buffers"]
        <= engine.MAX_PARAMETERS
        and all(
            math.isfinite(f["score"])
            and 0 < f["cpu_seconds"] <= engine.MAX_SECONDS
            and all(f[k] == v[k] for k in ("parameters", "buffers"))
            and all(math.isfinite(x) for x in f["loss"])
            for f in fits
        )
    ):
        raise ValueError("Invalid Discovery validation fits")


def verify(row):
    task = engine.TASKS[row["task"]]
    starter = row["starter"]
    base = starter["validation"]
    check_fit(base, engine.VALIDATION)
    models = row["models"]
    options = designs(task)
    if (
        row["protocol"] != study.fingerprint(task)
        or starter["candidate"] != {"config": {}}
        or starter["trial"] != 1
        or models.keys() != options.keys()
        or any(starter[k] != x for k, x in engine.compare(task, base, base).items())
    ):
        raise ValueError("Mismatched Discovery starter")
    for name, m in models.items():
        check_fit(m["validation"], engine.VALIDATION)
        check_fit(m["selection"], SEEDS)
        if m["source_id"] != study.digest(options[name][0]) or any(
            m["validation"][k] != m["selection"][k] for k in ("parameters", "buffers")
        ):
            raise ValueError("Mismatched candidate source or size")
    if row["winner"] != choose(task, base, models):
        raise ValueError("Incorrect validation winner")


@lru_cache(maxsize=1)
def panel():
    data = load(PANEL)
    for row in data.values():
        verify(row)
    return data


def prefix(task):
    if task.suite != "discovery":
        raise ValueError("Expected a Discovery task")
    row = panel()[task.id]
    original = row["starter"]
    name = row["winner"]
    source, idea = designs(task)[name]
    v = row["models"][name]["validation"]
    incumbent = {
        "trial": 2,
        "candidate": {"source": source},
        "hypothesis": idea,
        "validation": v,
        **engine.compare(task, original["validation"], v),
    }
    return json.loads(json.dumps([original, incumbent]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers, mp_context=get_context("fork")) as pool:
        rows = list(pool.map(measure, tasks()))
    for row in rows:
        verify(row)
    with args.output.open("x") as out:
        for row in rows:
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=out)
    print("Verified", len(rows), "validation tournaments", study.digest(rows))
