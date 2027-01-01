"""Build the architecture menus from validation measurements, without training.

Only the metric and track come from the refit files. The evaluator owns these
objects. Never serialize an Option (which contains both fits) into a prompt.
"""

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from examples.researchers.policies import ada_invent

RESULTS = Path(__file__).resolve().parents[1] / "autoresearch" / "results"
DISCOVERY = Path(__file__).with_name("discovery.csv")
ARCHIVE = Path(__file__).with_name("results") / "research-menus.jsonl"
COLUMNS = ("task_id", "trial", "source_sha256", "elements", "score_209", "score_331")
COUNTS = {
    "search": 20,
    "transfer": 50,
    "plateau": 30,
    "diagnosis": 50,
    "discovery": 50,
    "interactions": 40,
}


@dataclass(frozen=True)
class Option:
    candidate: dict
    description: str
    size: int
    scores: tuple[float, float]

    def __post_init__(self):
        if not self.description or not isinstance(self.size, int) or self.size < 1:
            raise ValueError("Missing description or invalid model size")
        if len(self.scores) != 2 or not all(map(math.isfinite, self.scores)):
            raise ValueError("Expected two finite validation scores")


@dataclass(frozen=True)
class Task:
    id: str
    metric: str
    track: str
    base: Option
    options: tuple[Option, ...]

    @property
    def suite(self):
        return self.id.split(".")[0]

    @property
    def family(self):
        return self.id.split(".")[1]


def digest(value):
    body = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(body.encode()).hexdigest()


def _read(name):
    with (RESULTS / f"{name}.jsonl").open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def _index(rows):
    result = {}
    for row in rows:
        key = row["task"]
        if key in result:
            raise ValueError(f"Duplicate task {key}")
        result[key] = row
    return result


def _configured(config, size, scores):
    text = ", ".join(f"{k}={config[k]}" for k in sorted(config))
    return Option({"config": config}, text, size, tuple(scores))


def _option(row):
    """Retain architecture and seed scores only, dropping labels and selections."""
    if "error" in row:
        raise ValueError("Cannot use an invalid trial")
    v = row["validation"]
    fits = v["fits"]
    scores = tuple(f["score"] for f in fits)
    if (
        [f["seed"] for f in fits] != [209, 331]
        or mean(scores) != v["score"]
        or any(f[k] != v[k] for f in fits for k in ("parameters", "buffers"))
    ):
        raise ValueError("Inconsistent validation record")
    candidate = row["candidate"]
    size = v["parameters"] + v["buffers"]
    if set(candidate) == {"config"}:
        return _configured(candidate["config"], size, scores)
    return Option(candidate, row["hypothesis"], size, scores)


def published_research():
    """Original Diagnosis and Interactions inputs from 0669fbf, before recalibration."""
    with ARCHIVE.open(encoding="utf-8") as stream:
        rows = list(map(json.loads, stream))
    if (
        digest(rows)
        != "2a192bb46dd5c80204af7a52dea57c49192e8da53c90f28b335dc934fc42aaef"
    ):
        raise ValueError("Changed published harness inputs")
    return _index(rows)


def _discovery():
    # The six variants exist before Ada orders them using validation feedback.
    # Regenerate the templates directly, excluding the score-dependent goal.
    with DISCOVERY.open(encoding="utf-8", newline="") as stream:
        rows = csv.DictReader(stream, strict=True)
        if tuple(rows.fieldnames or ()) != COLUMNS:
            raise ValueError("Unexpected Discovery header")
        by_task = defaultdict(dict)
        for row in rows:
            key = row["task_id"]
            trial = int(row["trial"])
            if trial in by_task[key] or None in row:
                raise ValueError(f"Duplicate or malformed Discovery row for {key}")
            by_task[key][trial] = row

    for entry in _read("discovery-hard/sessions"):
        session = entry["independent"]
        key = session["task"]
        base = session["trials"][1]
        if base != entry["expanded"]["trials"][1]:
            raise ValueError(f"Different Discovery incumbents for {key}")
        _, family, slug = key.split(".")
        make = {
            "dnn": ada_invent.dnn,
            "gr": ada_invent.gr,
            "sets": ada_invent.sets,
            "slm": ada_invent.slm,
            "tabular": ada_invent.tabular,
            "temporal": ada_invent.temporal,
            "vision": ada_invent.vision,
        }[family]
        measurements = by_task.pop(key, {})
        if set(measurements) != set(range(3, 9)):
            raise ValueError(f"Incomplete Discovery session for {key}")
        measured = {r["source_sha256"]: r for r in measurements.values()}
        options = []
        for i in range(6):
            source, description = make(slug, i)
            found = measured.pop(hashlib.sha256(source.encode()).hexdigest(), None)
            if found is None:
                raise ValueError(f"Discovery source mismatch for {key}")
            scores = float(found["score_209"]), float(found["score_331"])
            options.append(
                Option({"source": source}, description, int(found["elements"]), scores)
            )
        yield key, _option(base), options
    if by_task:
        raise ValueError("Unexpected Discovery tasks")


def _menus(archived):
    prefixes = _index(_read("plateaus"))
    for session in _read("search"):
        key = session["task"]
        trials = session["trials"]
        if len(trials) != 8:
            raise ValueError(f"Incomplete search history for {key}")
        base, edits = trials[0], trials[1:]
        if key.startswith("plateau."):
            # The independent random control overlaps the four fixed probes.
            # Use the first four genuinely new candidates, in control order.
            prefix = prefixes[key]
            prior = prefix["trials"]
            base = prior[prefix["lock"]["selected"] - 1]
            seen = [t["candidate"] for t in prior]
            edits = [t for t in edits if t["candidate"] not in seen][:4]
            if len(prior) != 4 or len(edits) != 4:
                raise ValueError(f"Incomplete Plateau history for {key}")
        yield key, _option(base), list(map(_option, edits))

    yield from _discovery()

    if archived:
        for key, row in archived.items():
            yield (
                key,
                _configured(**row["base"]),
                [_configured(**option) for option in row["options"]],
            )
        return

    for record in _read("diagnosis-ablations"):
        options = {
            name: _option(
                {
                    "candidate": {"config": {"adapter": name}},
                    "validation": v,
                }
            )
            for name, v in record["validation"].items()
        }
        base = options.pop("standard")
        if len(options) not in (7, 8):
            raise ValueError(f"Incomplete adapter panel for {record['task']}")
        yield record["task"], base, list(options.values())

    for run in _read("research-search"):
        if run["task"].startswith("interactions."):
            trials = run["trials"]
            if len(trials) != 4:
                raise ValueError(f"Incomplete factorial design for {run['task']}")
            yield run["task"], _option(trials[0]), list(map(_option, trials[1:]))


def load_tasks(*, current=False) -> dict[str, Task]:
    """Use the published menus by default. Fresh refits require the current registry."""
    archived = {} if current else published_research()
    metadata = _index(
        row for name in ("refits", "research-refits") for row in _read(name)
    )
    metadata.update(archived)
    tasks = {}
    for key, base, options in _menus(archived):
        row = metadata[key]
        if row["track"] not in {"perf", "quality"} or row["metric"] not in {
            "ndcg@10",
            "accuracy",
            "nll",
            "rmse",
        }:
            raise ValueError(f"Unsupported objective for {key}")
        hashes = {digest(o.candidate) for o in [base, *options]}
        if key in tasks or len(hashes) != len(options) + 1:
            raise ValueError(f"Duplicate task or candidate for {key}")
        options.sort(key=lambda o: digest([key, o.candidate]))
        tasks[key] = Task(key, row["metric"], row["track"], base, tuple(options))
    if (
        tasks.keys() != metadata.keys()
        or Counter(t.suite for t in tasks.values()) != COUNTS
    ):
        raise ValueError("Incomplete architecture suite")
    return dict(sorted(tasks.items()))
