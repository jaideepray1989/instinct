"""Build the architecture menus from validation measurements, without training.

Only the metric and track come from the refit files. The evaluator owns these
objects. Never serialize an Option (which contains both fits) into a prompt.
"""

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean

RESULTS = Path(__file__).resolve().parents[1] / "autoresearch" / "results"
DISCOVERY = Path(__file__).with_name("discovery.csv")
PUBLISHED = Path(__file__).with_name("published")
PUBLISHED_REVISION = "0669fbf0fc9d83e8b56590858b132bfc348c2b16"
# This is the original plan's menu commitment, not a digest of revised data.
PUBLISHED_MENU_DIGEST = "d0c994d4c1118312bd0e35ea9bcf4fe0a2e14f092ed046c861533f0c5c2a9fe2"
PUBLISHED_PROBLEMS_DIGEST = "090ae5e362a942d266fd09b7edefd13dacc807b6d72aa785da97b4bfc2ac926f"
PUBLISHED_SOURCES_DIGEST = "5931d52fc2810719451b45fb58234e0588e2ce8b25b6082234c573242fa7f1cb"
PUBLISHED_PROTOCOLS_DIGEST = "185ec1687891f8434056baf771434b03a8fa2eb76c7a79549faefd11a05aac63"
FAMILIES = ("dnn", "gr", "sets", "slm", "tabular", "temporal", "vision")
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
    if "config" in candidate:
        config = candidate["config"]
        text = ", ".join(f"{k}={config[k]}" for k in sorted(config))
    else:
        text = row["hypothesis"]
    return Option(candidate, text, v["parameters"] + v["buffers"], scores)


def _discovery():
    from examples.researchers.policies import ada_invent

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


def _menus():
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

    yield from _discovery()


def load_current_tasks() -> dict[str, Task]:
    """Build menus from the current AutoResearch validation results."""
    metadata = _index(
        row for name in ("refits", "research-refits") for row in _read(name)
    )
    tasks = {}
    for key, base, options in _menus():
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


def load_tasks() -> dict[str, Task]:
    """Load exactly the menu/validation inputs used by both published studies.

    AutoResearch is a moving upstream benchmark. Its recalibrations must not
    silently change the meaning of frozen Luna responses or selection locks.
    """
    tasks = {}

    def option(row):
        return Option(**{**row, "scores": tuple(row["scores"])})

    for family in FAMILIES:
        with (PUBLISHED / f"{family}.jsonl").open(encoding="utf-8") as stream:
            for row in map(json.loads, stream):
                task = Task(
                    **{
                        **row,
                        "base": option(row["base"]),
                        "options": tuple(map(option, row["options"])),
                    }
                )
                if task.id in tasks or task.family != family:
                    raise ValueError(f"Duplicate or misplaced published task {task.id}")
                tasks[task.id] = task
    if digest({key: asdict(task) for key, task in tasks.items()}) != PUBLISHED_MENU_DIGEST:
        raise ValueError("Published architecture menus or validation scores changed")
    return dict(sorted(tasks.items()))


def load_problems():
    """The exact blind problem descriptions used for the recorded Luna rankings."""
    problems = json.loads((PUBLISHED / "problems.json").read_text(encoding="utf-8"))
    if digest(problems) != PUBLISHED_PROBLEMS_DIGEST:
        raise ValueError("Published blind problem descriptions changed")
    return problems


def load_sources():
    """Map archived interaction tasks to their original shared workloads."""
    sources = json.loads((PUBLISHED / "sources.json").read_text(encoding="utf-8"))
    if digest(sources) != PUBLISHED_SOURCES_DIGEST:
        raise ValueError("Published interaction workload groups changed")
    return sources


def require_current(picks, tasks):
    """Never refit old menu indices against changed upstream model protocols."""
    current = load_current_tasks()
    changed = sorted(key for key in picks if current.get(key) != tasks[key])
    if not changed:
        # A menu can be identical even after evaluator source changes. Bind
        # fresh refits to the original protocol, not just matching indices.
        from benchmark.autoresearch.engine import TASKS
        from benchmark.autoresearch.study import fingerprint

        protocols = json.loads((PUBLISHED / "protocols.json").read_text(encoding="utf-8"))
        if digest(protocols) != PUBLISHED_PROTOCOLS_DIGEST:
            raise ValueError("Published evaluator protocol commitments changed")
        changed = sorted(
            key for key in picks if fingerprint(TASKS[key]) != protocols[key]
        )
    if changed:
        raise ValueError(
            "Cannot refit published menus on changed AutoResearch inputs or protocols "
            f"({len(changed)} tasks, first: {changed[0]}). "
            f"Use source revision {PUBLISHED_REVISION} for fresh refits of this study."
        )
