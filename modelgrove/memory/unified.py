"""Compare screened challengers directly with the draft they would displace."""

from hashlib import sha256
from math import sqrt
from random import Random

from .utility_ranker import rerank

POLICIES = ("unified", "uncertainty", "exploration")
WEIGHT = 0.25
EPSILON = 0.20


def select(original, alternatives, history, *, target, family, policy, seed, key):
    """Retain the original on ties. Return a zero-based index into alternatives.

    Every option has a base evidence score and a mechanism tag. The uncertainty
    allowance is a decision heuristic, not a calibrated confidence interval.
    """
    if policy not in POLICIES:
        raise ValueError("Unknown unified selection policy")
    ranked = rerank(
        [original, *alternatives],
        history,
        policy="contextual",
        target=target,
        family=family,
        seed=seed,
        key=key,
        alpha=WEIGHT,
    )
    incumbent = next(row for row in ranked if row["index"] == 0)
    challengers = []
    for row in ranked:
        if row is incumbent:
            continue
        gap = row["score"] - incumbent["score"]
        margin = WEIGHT * sqrt(
            1 / (4 + incumbent["stats"]["local_tasks"])
            + 1 / (4 + row["stats"]["local_tasks"])
        )
        challengers.append(dict(row, index=row["index"] - 1, gap=gap, margin=margin))
    if policy == "uncertainty":
        challengers.sort(key=lambda row: row["gap"] - row["margin"], reverse=True)

    winner = None
    if challengers:
        best = challengers[0]
        if best["gap"] > (best["margin"] if policy == "uncertainty" else 0.0):
            winner = best
        if policy == "exploration":
            # Explore near ties, never a vetoed alternative or a clear regression.
            rng = Random(sha256(f"{seed}/{target}/{key}/explore".encode()).digest())
            pool = [row for row in challengers if abs(row["gap"]) <= row["margin"]]
            if pool and abs(best["gap"]) <= best["margin"] and rng.random() < EPSILON:
                n = min(row["stats"]["tasks"] for row in pool)
                winner = rng.choice([row for row in pool if row["stats"]["tasks"] == n])
                winner["explored"] = True
                challengers.remove(winner)
                challengers.insert(0, winner)
    return {
        "original": incumbent,
        "ranking": challengers,
        "picked": None if winner is None else winner["index"],
        "basis": (
            "keep" if winner is None else "explore" if winner["explored"] else "replace"
        ),
    }
