"""Discovery against a fixed incumbent, with two independently provisioned packs."""

import math
from pathlib import Path
from statistics import mean

import torch

from . import engine, incumbents, judge, scoring, study
from .incumbents import RULES

RULE_ID = study.digest(
    [RULES, Path(__file__).read_text(), Path(incumbents.__file__).read_text()]
)


def start(task):
    return {
        "task": task.id,
        "protocol": study.fingerprint(task),
        "scoring": scoring.RULE_ID,
        "challenge": RULE_ID,
        "trials": incumbents.prefix(task),
    }


def check(run, *, require_edit=False):
    task = engine.TASKS[run["task"]]
    if (
        run.get("challenge") != RULE_ID
        or run.get("scoring") != scoring.RULE_ID
        or run["protocol"] != study.fingerprint(task)
        or run["trials"][:2] != incumbents.prefix(task)
    ):
        raise ValueError("Changed Discovery incumbent, scoring rule or session")
    history = run["trials"]
    if not 2 <= len(history) <= engine.BUDGET:
        raise ValueError("Invalid Discovery budget")
    valid = 0
    seen = [r["candidate"] for r in history[:2]]
    for i, row in enumerate(history[2:], 3):
        if row["trial"] != i:
            raise ValueError("Invalid Discovery trial number")
        if "error" in row:
            if row.get("eligible") or "validation" in row:
                raise ValueError("Invalid proposal cannot have a score")
            continue
        candidate = row["candidate"]
        if (
            set(candidate) != {"source"}
            or candidate in seen
            or not row["hypothesis"].strip()
        ):
            raise ValueError("Expected a distinct reviewed architecture and hypothesis")
        seen.append(candidate)
        v = row["validation"]
        incumbents.check_fit(v, engine.VALIDATION)
        expected = engine.compare(task, history[0]["validation"], v)
        if any(row[k] != x for k, x in expected.items()):
            raise ValueError("Invalid trial comparison")
        valid += 1
    if require_edit and not valid:
        raise ValueError("Test at least one valid new architecture before locking")
    return task


def margin(metric, reference):
    if metric == "ndcg@10":
        return RULES["min_absolute_ndcg_increase"]
    return max(1e-9, abs(reference) * RULES["min_relative_error_reduction"])


def compare_scores(metric, before, after):
    """Positive changes close the gap to zero loss or perfect NDCG."""
    if (
        len(before) != len(after)
        or not before
        or not all(math.isfinite(x) for x in [*before, *after])
    ):
        raise ValueError("Expected matched, finite scores")
    ranking = metric == "ndcg@10"
    sign = 1 if ranking else -1
    a, b = mean(before), mean(after)
    deltas = [sign * (y - x) for x, y in zip(before, after, strict=True)]
    severe = any(
        (
            x - y >= RULES["max_ndcg_loss"] - 1e-12
            if ranking
            else y > x and y >= RULES["max_error_ratio"] * x
        )
        for x, y in zip(before, after, strict=True)
    )
    scale = max(1 - a, 1 - b) if ranking else max(a, b)
    low, high = scoring.paired_interval(deltas)
    return {
        "incumbent": a,
        "selected": b,
        "delta": mean(deltas),
        "minimum": margin(metric, a),
        "wins": sum(d > 0 for d in deltas),
        "interval": [low, high],
        "severe": severe,
        "headroom_fraction": mean(deltas) / max(scale, 1e-9),
    }


def assess(run, packs):
    """Combine raw measurements, keeping confirmation distinct from effect size."""
    task = check(run, require_edit=True)
    study.check_lock(run)
    chosen = run["lock"]["selected"]
    if chosen == 1:
        raise ValueError("Select the incumbent or a new model")
    rows = run["trials"]
    control = rows[1]["validation"]
    selected = rows[chosen - 1]["validation"]

    def scores(v):
        return [f["score"] for f in v["fits"]]

    val = compare_scores(task.metric, scores(control), scores(selected))
    if (
        len(packs) != RULES["packs"]
        or len({p["pack"] for p in packs}) != RULES["packs"]
    ):
        raise ValueError("Discovery requires two different test packs")
    measurements = []
    for p in packs:
        if (
            p["commitment"] != run["commitment"]
            or p["task"] != task.id
            or p["selected"] != chosen
            or p["metric"] != task.metric
            or p["examples"] <= 0
            or len(p["pack"]) != 64
            or len(p["final"]) != len(engine.REFITS)
            or p["incumbent_size"] != control["parameters"] + control["buffers"]
            or p["final_size"] != selected["parameters"] + selected["buffers"]
            or (chosen == 2 and p["final"] != p["incumbent"])
        ):
            raise ValueError("Mismatched Discovery refit")
        measurements.append(compare_scores(task.metric, p["incumbent"], p["final"]))
    minimum_reached = val["delta"] >= val["minimum"] - 1e-12
    severe = any(m["severe"] for m in measurements)
    confirmed = (
        minimum_reached
        and not severe
        and all(
            m["delta"] >= m["minimum"] - 1e-12 and m["wins"] > len(engine.REFITS) / 2
            for m in measurements
        )
    )
    points = (
        -100.0 if severe else 100 * min(m["headroom_fraction"] for m in measurements)
    )
    edits = len(rows) - 2
    return {
        "rule": RULE_ID,
        "reference_trial": 2,
        "confirmed": confirmed,
        "supported": confirmed
        and all(m["interval"][0] >= m["minimum"] - 1e-12 for m in measurements),
        "validation": val,
        "test": measurements,
        "severe": severe,
        "points": points,
        "edits": edits,
        "invalid": run["lock"]["invalid"],
        "points_per_edit": points / edits,
        "validation_fit_cpu_seconds": sum(
            f["cpu_seconds"]
            for r in rows[2:]
            if "validation" in r
            for f in r["validation"]["fits"]
        ),
        "elements_ratio": packs[0]["final_size"] / packs[0]["incumbent_size"],
    }


def score(run, pack, replication, reviewed=False, *, profile=False):
    task = check(run, require_edit=True)
    study.check_lock(run)
    if not reviewed:
        raise ValueError("Discovery scoring requires --allow-reviewed-code")
    a, b = [judge.private_data(task, path) for path in (pack, replication)]
    if a[2] == b[2] or not set(a[1]).isdisjoint(b[1]) or torch.equal(a[0][0], b[0][0]):
        raise ValueError(
            "Use two fresh packs with different inputs and disjoint refit seeds"
        )
    chosen = run["lock"]["selected"]
    if chosen == 1:
        raise ValueError("Select the incumbent or a new model")
    ref = run["trials"][1]["candidate"]
    candidate = run["trials"][chosen - 1]["candidate"]
    results = []
    for data, seeds, identity in (a, b):
        prior = engine.evaluate(task, ref, seeds, data)
        final = prior if chosen == 2 else engine.evaluate(task, candidate, seeds, data)
        results.append(
            {
                "pack": identity,
                "task": task.id,
                "selected": chosen,
                "metric": task.metric,
                "commitment": run["commitment"],
                "examples": len(data[1]),
                "incumbent": [f["score"] for f in prior["fits"]],
                "final": [f["score"] for f in final["fits"]],
                "incumbent_size": prior["parameters"] + prior["buffers"],
                "final_size": final["parameters"] + final["buffers"],
            }
        )
    result = {
        "task": task.id,
        "commitment": run["commitment"],
        "selected": chosen,
        "packs": results,
        "assessment": assess(run, results),
    }
    if profile:
        from . import resources

        result["profile"] = {
            "incumbent": resources.profile(task, ref),
            "selected": resources.profile(task, candidate),
        }
    return result


def description(task):
    row = incumbents.prefix(task)[1]
    v = row["validation"]
    return {
        "mode": "hard",
        "rule": RULE_ID,
        "incumbent": {
            "trial": 2,
            "score": v["score"],
            "elements": v["parameters"] + v["buffers"],
        },
        "remaining": engine.BUDGET - 2,
        "target": instructions(task),
    }


def instructions(task):
    threshold = (
        f"raise NDCG@10 by {RULES['min_absolute_ndcg_increase']}"
        if task.metric == "ndcg@10"
        else f"reduce {task.metric.upper()} by {RULES['min_relative_error_reduction']:.0%}"
    )
    risk = (
        f"an NDCG drop of {RULES['max_ndcg_loss']} or more"
        if task.metric == "ndcg@10"
        else f"a loss or error at least {RULES['max_error_ratio']:g} times the incumbent's"
    )
    return (
        f"Your control is the incumbent in model.py (trial 2). Test at least one new design. "
        f"To succeed, {threshold} or more on validation and on each of two fresh test packs. "
        f"Win a majority of refits per pack and avoid {risk} on any held-out refit. "
        "The score measures the fraction of remaining error removed on the worse pack. "
        "Keep the incumbent if no new model improves it."
    )
