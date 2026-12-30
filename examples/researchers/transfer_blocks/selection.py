"""Use the two existing validation seeds to screen a last-pair promotion."""

from math import isfinite
from statistics import mean


def _scores(row):
    fits = row["validation"]["fits"]
    scores = {fit["seed"]: fit["score"] for fit in fits}
    if len(fits) != 2 or len(scores) != 2 or not all(map(isfinite, scores.values())):
        raise ValueError("Expected two finite scores on distinct validation seeds")
    return scores


def promotion(reference, contender):
    """Limit a one-seed reversal to the size of the average paired gain."""
    before, after = _scores(reference), _scores(contender)
    if before.keys() != after.keys():
        raise ValueError("Mismatched validation seeds")
    gains = [after[k] - before[k] for k in sorted(before)]
    average, worst = mean(gains), min(gains)
    return {
        "trial": contender["trial"],
        "mean_gain": average,
        "worst_gain": worst,
        "admit": average > 0 and worst >= -average - 1e-12,
    }


def shortlist(task, trials):
    """Select among the four-edit leader and stable improvements in the last pair."""
    from benchmark.autoresearch import study

    if len(trials) != 8 or [r["trial"] for r in trials] != list(range(1, 9)):
        raise ValueError("Expected one completed six-edit Discovery history")
    if task.family not in ("dnn", "gr"):
        return {"selected": study.best_trial(task, trials)["trial"], "checks": []}
    if task.metric != "ndcg@10" or task.track != "quality":
        raise ValueError("The paired gain rule requires a ranking quality task")
    # Skip the starter. The incumbent is eligible even if no edit improves it.
    leader = study.best_trial(task, trials[1:6])
    finalists, checks = [leader], []
    for row in trials[6:]:
        if not row.get("eligible"):
            continue
        check = promotion(leader, row)
        checks.append(check)
        if check["admit"]:
            finalists.append(row)
    return {
        "fallback": leader["trial"],
        "checks": checks,
        "selected": study.best_trial(task, finalists)["trial"],
    }
