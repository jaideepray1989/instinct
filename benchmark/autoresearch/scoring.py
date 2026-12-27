"""Prospective scoring rules. Immutable historical reports keep their original labels."""

import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t as student

from .engine import compare
from .spec import CONFIGS

RULES = json.loads((CONFIGS / "scoring.json").read_text(encoding="utf-8"))
if not all(0 < v < 1 for v in RULES.values()):
    raise ValueError("Scoring settings must be fractions strictly between zero and one")
RULE_ID = hashlib.sha256(
    Path(__file__).read_bytes() + json.dumps(RULES, sort_keys=True).encode()
).hexdigest()


def paired_interval(deltas):
    """Two-sided Student interval for the mean over paired initialization seeds."""
    if len(deltas) < 2 or not all(math.isfinite(x) for x in deltas):
        raise ValueError("Expected at least two finite paired differences")
    center = mean(deltas)
    q = float(student.ppf((1 + RULES["confidence"]) / 2, len(deltas) - 1))
    half_width = q * stdev(deltas) / math.sqrt(len(deltas))
    return [center - half_width, center + half_width]


def gate(task, reference, candidate):
    return compare(task, reference, candidate)["eligible"]


def minimum(task, score, reference_size, starter_size):
    if task.track == "perf":
        return RULES["min_relative_element_reduction"] * reference_size / starter_size
    if task.metric in ("rmse", "nll"):
        return max(1e-9, RULES["min_relative_loss_reduction"] * abs(score))
    return RULES["min_absolute_accuracy_or_ndcg"]


def measurement(scores, elements):
    return {"score": mean(scores), "parameters": elements, "buffers": 0}


def assess(task, run, result, incumbent=1, scores=None, size=None):
    """Recompute both gates independently from the measurements, including old runs."""
    rows = run["trials"]
    starter = rows[0]["validation"]
    prior = rows[incumbent - 1]["validation"]
    selected = rows[run["lock"]["selected"] - 1]["validation"]
    original = measurement(result["baseline"], result["baseline_size"])
    scores = result["baseline"] if scores is None else scores
    size = result["baseline_size"] if size is None else size
    reference = measurement(scores, size)
    final = measurement(result["final"], result["final_size"])
    gates = {
        "validation_starter": gate(task, starter, selected),
        "validation_incumbent": gate(task, prior, selected),
        "test_starter": gate(task, original, final),
        "test_incumbent": gate(task, reference, final),
    }
    eligible = all(gates.values())
    sign = -1 if task.metric in ("nll", "rmse") else 1
    paired = [sign * (a - b) for a, b in zip(result["final"], scores, strict=True)]
    lo, hi = paired_interval(paired)
    wins = sum(x > 0 for x in paired)
    base_size = result["baseline_size"]
    val_base_size = starter["parameters"] + starter["buffers"]
    val_prior_size = prior["parameters"] + prior["buffers"]
    val_final_size = selected["parameters"] + selected["buffers"]
    lower = minimum(task, prior["score"], val_prior_size, val_base_size)
    threshold = minimum(task, reference["score"], size, base_size)
    if task.track == "perf":
        validation = (val_prior_size - val_final_size) / val_base_size
        delta = (size - result["final_size"]) / base_size

        # Non-inferiority uses paired margins to account for a relative loss tolerance.
        def safety(reference_scores):
            differences = [
                sign * (a - b) + (0.05 * b if sign < 0 else 0.02)
                for a, b in zip(result["final"], reference_scores, strict=True)
            ]
            return paired_interval(differences)[0]

        support = min(safety(scores), safety(result["baseline"])) >= 0
        consistent = (
            True  # Size is deterministic. Predictive quality has separate gates.
        )
    else:
        validation = sign * (selected["score"] - prior["score"])
        delta = mean(paired)
        consistent = wins > len(paired) / 2
        support = lo >= threshold
    confirmed = eligible and validation >= lower and delta >= threshold and consistent
    return {
        "rule": RULE_ID,
        "reference_trial": incumbent,
        "quality_gates": gates,
        "eligible": eligible,
        "validation_minimum": lower,
        "test_minimum": threshold,
        "validation_delta": validation,
        "delta": delta if eligible else None,
        "quality_delta": mean(paired),
        "paired_quality_interval": [lo, hi],
        "confidence": RULES["confidence"],
        "quality_wins": wins,
        "elements_saved": size - result["final_size"],
        "confirmed": confirmed,
        "supported": confirmed and support,
    }
