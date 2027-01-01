"""Score one locked 2×2 experiment against two independent evaluator packs."""

import torch

from . import judge, research, study


def verdict(run, first, second):
    """Keep the two contrasts separate so one strong draw cannot mask a reversal."""
    if first["pack"] == second["pack"]:
        raise ValueError("Interactions requires two distinct packs")
    for record in (first, second):
        if (
            record["task"] != run["task"]
            or record["commitment"] != run["commitment"]
            or record["selected"] != run["lock"]["selected"]
        ):
            raise ValueError("Interaction measurements must share a locked session")
    return research.interaction_verdict(
        run["prediction"]["choice"],
        first["interactions"]["test"],
        second["interactions"]["test"],
    )


def score(run, pack, replication, *, profile=False):
    """Keep the primary model assessment and expose both sets of arm scores."""
    task = study.check_lock(run)
    if task.suite != "interactions":
        raise ValueError("Expected an Interactions task")
    a, b = [judge.private_data(task, path) for path in (pack, replication)]
    if a[2] == b[2] or not set(a[1]).isdisjoint(b[1]) or torch.equal(a[0][0], b[0][0]):
        raise ValueError(
            "Use two fresh packs with different inputs and disjoint refit seeds"
        )
    first = judge.score(run, pack, profile=profile)
    second = judge.score(run, replication)
    decision = verdict(run, first, second)
    first["replication"] = second
    first["interactions"].update(decision)
    return first
