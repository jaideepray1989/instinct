"""A research session contains only training and validation feedback until locked."""

import hashlib
import json
import random
from copy import deepcopy
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from statistics import mean

from . import research, scoring, search
from .engine import (
    BUDGET,
    VALIDATION,
    compare,
    evaluate,
    owner,
    public_data,
    public_seed,
    recorded_task,
    retired_task,
)
from .spec import PROTOCOL


def digest(value):
    body = json.dumps(
        value, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()
    return hashlib.sha256(body).hexdigest()


@lru_cache(maxsize=1)
def _legacy_receipts():
    # A protocol keeps its original identifier only for the exact source and
    # settings verified during the namespace migration.
    path = Path(__file__).with_name("results") / "legacy-protocols.json"
    return json.loads(path.read_text(encoding="utf-8"))


def fingerprint(task):
    folder = Path(__file__).parent
    sources = [
        folder / name for name in ("engine.py", "spec.py", "study.py", "judge.py")
    ]
    module = owner(task)
    sources.append(Path(module.__file__))
    if module is search and task.slug in search.ORIGINAL:
        # Reused workloads also depend on the module that generates them.
        sources.append(Path(search.ORIGINAL[task.slug].__file__))
    if task.suite in research.SUITES:
        sources.append(folder / "research.py")
        if task.suite in ("discovery", "interactions"):
            sources.extend(folder / name for name in ("language.py", "vision.py"))
        if task.suite == "interactions":
            sources.extend(
                folder / name
                for name in ("structured.py", "plateau_structured.py", "recsys.py")
            )
    if task.policy.plateau:
        sources.append(folder / "plateau.py")
        # The camera, bag and assay tasks reuse original source partitions.
        if task.family == "vision" or task.slug == "digit-share":
            sources.append(folder / "vision.py")
        if task.slug == "assay-alcohol":
            sources.append(folder / "structured.py")
    key = digest(
        [
            asdict(task),
            asdict(task.policy),
            asdict(PROTOCOL),
            *[p.read_text(encoding="utf8") for p in sources],
        ]
    )
    return _legacy_receipts().get(key, key)


def session_task(run):
    """Find the task version that produced a session, including retired versions."""
    first = retired_task(run["task"])
    if first is not None and fingerprint(first) == run["protocol"]:
        return first
    task = recorded_task(run["task"])
    if fingerprint(task) != run["protocol"]:
        raise ValueError("Task or protocol changed")
    return task


def new_session(task):
    run = {
        "task": task.id,
        "protocol": fingerprint(task),
        "scoring": scoring.RULE_ID,
        "trials": [],
    }
    attempt(run, {"config": task.baseline}, "Measure the unchanged starter.")
    return run


def attempt(run, candidate, hypothesis):
    if "lock" in run:
        raise ValueError("This session is locked")
    history = run["trials"]
    if len(history) >= BUDGET:
        raise ValueError("Trial budget exhausted")
    task = session_task(run)
    if run.get("scoring", scoring.RULE_ID) != scoring.RULE_ID:
        raise ValueError("Task or protocol changed")
    if task is retired_task(run["task"]):
        raise ValueError("Start a new session. This one used a retired task version")
    if history and task.suite in ("diagnosis", "interactions"):
        research.validate_prediction(task, run.get("prediction"))
    candidate = deepcopy(candidate)
    row = {"trial": len(history) + 1, "candidate": candidate, "hypothesis": hypothesis}
    try:
        if not isinstance(candidate, dict) or set(candidate) not in (
            {"config"},
            {"source"},
        ):
            raise ValueError("Submit exactly one configuration or reviewed source file")
        if history:
            research.check_trial(task, candidate)
        if not hypothesis.strip():
            raise ValueError("State a hypothesis before fitting")
        if any(r["candidate"] == candidate for r in history):
            raise ValueError("Duplicate proposal")
        result = evaluate(task, candidate, VALIDATION, public_data(task.id, "val"))
        row["validation"] = result
        base = history[0]["validation"] if history else result
        row.update(compare(task, base, result))
        if "plateau" in run and task.track == "perf":
            from .plateau import check_prefix

            index = check_prefix(run)["lock"]["selected"]
            row["incumbent_eligible"] = scoring.gate(
                task, history[index - 1]["validation"], result
            )
            if not row["incumbent_eligible"]:
                row.update(eligible=False, gain=None)
    except Exception as e:
        if not history:
            raise
        row["error"] = f"{type(e).__name__}: {str(e)[:320]}"
    history.append(row)
    return row


def best_trial(task, history):
    """Apply the suite's tie rule to eligible validation results."""

    def priority(row):
        if task.policy.tie_break == "first":
            return (row["gain"],)
        size = row["validation"]["parameters"] + row["validation"]["buffers"]
        secondary = row["quality_gain"] if task.track == "perf" else -size
        return row["gain"], secondary, digest(row["candidate"])

    return max((r for r in history if r.get("eligible")), key=priority)


def lock(run, pick=None):
    if "lock" in run:
        raise ValueError("Already locked")
    if run.get("scoring", scoring.RULE_ID) != scoring.RULE_ID:
        raise ValueError("Scoring policy changed")
    history = run["trials"]
    eligible = [r for r in history if r.get("eligible")]
    task = session_task(run)
    research.check_session(task, run)
    best = best_trial(task, eligible)
    chosen = best["trial"] if pick is None else pick
    if chosen not in {r["trial"] for r in eligible}:
        raise ValueError("Choose a valid, eligible trial")
    curve = []
    for r in history:
        curve.append(max(curve[-1] if curve else 0.0, r.get("gain") or 0.0))
    # Early stops carry their best score through the unused slots.
    curve += [curve[-1]] * (BUDGET - len(curve))
    run["lock"] = {
        "selected": chosen,
        "validation_best": best["trial"],
        "trials_used": len(history),
        "first_edit_gain": history[1].get("gain") if len(history) > 1 else None,
        "best_curve": curve,
        "mean_best_gain": mean(curve),
        "invalid": sum("error" in row for row in history),
    }
    run["commitment"] = digest(run)
    return run["commitment"]


def check_lock(run):
    raw = {k: v for k, v in run.items() if k != "commitment"}
    if "lock" not in raw or digest(raw) != run.get("commitment"):
        raise ValueError("Missing lock or modified session")
    if not 1 <= len(run["trials"]) <= BUDGET:
        raise ValueError("Invalid trial count")
    task = session_task(run)
    if run["trials"][0]["candidate"] != {"config": task.baseline}:
        raise ValueError("Protocol or baseline mismatch")
    trial = run["lock"]["selected"]
    if not isinstance(trial, int) or not 1 <= trial <= len(run["trials"]):
        raise ValueError("Invalid selection")
    replay = {k: v for k, v in raw.items() if k != "lock"}
    lock(replay, trial)
    if replay["commitment"] != run["commitment"]:
        raise ValueError("Inconsistent selection summary")
    return task


def control(task):
    """Fixed random search without replacement. Each task has its own stable draw."""
    if task.suite in research.SUITES:
        raise ValueError("Use validate_research for this suite's experimental design")
    rng = random.Random(public_seed(task, "control"))
    options = list(task.grid())[1:]
    run = new_session(task)
    for config in rng.sample(options, BUDGET - 1):
        attempt(run, {"config": config}, "Uniform random architecture control.")
    lock(run)
    return run
