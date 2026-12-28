"""Rank applicable interventions using past validation, without touching model weights.

An application is a measured intervention, not a retrieved citation. Rows are
aggregated by task before a mechanism gets credit. No optional dependencies.
"""

from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from random import Random
from statistics import mean

from .records import number, text

POLICIES = ("plain", "evidence", "global", "contextual", "explore", "shuffled")


@dataclass(frozen=True)
class Application:
    task: str
    family: str
    mechanism: str
    reward: int
    exposure: tuple[str, ...] = ()

    def __post_init__(self):
        if not all(text(s) for s in (self.task, self.family, self.mechanism)):
            raise ValueError("An application requires a task, family and mechanism")
        if type(self.reward) is not int or self.reward not in (-1, 0, 1):
            raise ValueError("Invalid application reward")


def reward(gains, minimum):
    """Use signed paired validation changes relative to the pre-pair leader.

    Callers match distinct seeds and drop partial and failed fits before use.
    """
    if not number(minimum) or minimum <= 0 or not all(number(x) for x in gains):
        raise ValueError("Expected finite gains and a positive margin")
    if len(gains) < 2:
        return None
    if min(gains) > 0 and mean(gains) >= minimum:
        return 1
    if max(gains) < 0 and mean(gains) <= -minimum:
        return -1
    return 0


def estimate(applications, *, target, family, mechanism, smoothing=4, shrinkage=4):
    """Give each distinct task one fractional vote and shrink towards global."""
    if not all(text(k) for k in (target, family, mechanism)):
        raise ValueError("Missing context")
    if not all(number(x) and x > 0 for x in (smoothing, shrinkage)):
        raise ValueError("Positive smoothing and shrinkage required")
    by_task = defaultdict(list)
    local = set()
    key = target.strip().casefold()
    for event in applications:
        if event.mechanism != mechanism or any(
            s.strip().casefold() == key for s in (event.task, *event.exposure)
        ):
            continue
        by_task[event.task].append(event.reward)
        if event.family == family:
            local.add(event.task)
    votes = {task: mean(values) for task, values in by_task.items()}
    base = sum(votes.values()) / (len(votes) + smoothing)
    contextual = (sum(v for t, v in votes.items() if t in local) + shrinkage * base) / (
        len(local) + shrinkage
    )
    return {
        "tasks": len(votes),
        "local_tasks": len(local),
        "global": base,
        "contextual": contextual,
    }


def rerank(
    candidates,
    applications,
    *,
    policy,
    target,
    family,
    key,
    seed,
    alpha=0.25,
    epsilon=0.2,
):
    """Reorder an already screened slate. Never relax eligibility for exploration.

    Each option needs a mechanism and base score. Its original index identifies
    the decision. Use an independent seed per replicate and a stable review key.
    """
    if policy not in POLICIES or not text(target) or not text(family) or not text(key):
        raise ValueError("Expected a known policy and nonempty context")
    if (
        type(seed) is not int
        or not number(alpha)
        or alpha < 0
        or not number(epsilon)
        or not 0 <= epsilon <= 1
    ):
        raise ValueError("Invalid ranking parameters")
    if policy == "plain":
        return []
    rng = Random(sha256(f"{seed}/{target}/{key}".encode()).digest())
    rows = []
    history = tuple(applications)
    for i, option in enumerate(candidates):
        tag = option["mechanism"]
        score = option["base"]
        if not number(score):
            raise ValueError("Nonfinite base score")
        stats = estimate(history, target=target, family=family, mechanism=tag)
        utility = (
            0.0
            if policy == "evidence"
            else stats["global" if policy == "global" else "contextual"]
        )
        rows.append(
            {
                "index": i,
                "mechanism": tag,
                "base": score,
                "stats": stats,
                "utility": utility,
                "explored": False,
            }
        )
    if policy == "shuffled":
        # Permute the bonus, preserving baseline relevance and the admissible set.
        values = [r["utility"] for r in rows]
        rng.shuffle(values)
        for row, value in zip(rows, values):
            row["utility"] = value
    for row in rows:
        row["score"] = row["base"] + alpha * row["utility"]
    rows.sort(key=lambda r: -r["score"])
    if policy == "explore" and len(rows) > 1 and rng.random() < epsilon:
        fewest = min(r["stats"]["tasks"] for r in rows)
        choice = rng.choice([r for r in rows if r["stats"]["tasks"] == fewest])
        choice["explored"] = True
        rows.remove(choice)
        rows.insert(0, choice)
    return rows
