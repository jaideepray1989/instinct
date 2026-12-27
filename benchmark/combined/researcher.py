"""Evidence-gated research decisions before the next architecture experiment."""

from benchmark.autoresearch import challenge, study
from modelgrove.memory.evidence import rank

from . import evidence
from .selective import history


def state(run, *, through, memory=None, study_name=None, as_of=None, prior=()):
    """Rebuild research state from the released prefix, before generating a pair."""
    if through not in (4, 6):
        raise ValueError("Decide after either the first or second pair")
    task, stalls, earlier = history(run, through)
    rows = run["trials"][:through]
    leader = study.best_trial(task, rows)
    recent = earlier[-2:]
    # Retrieve against attempted mechanisms, with no access to future drafts.
    packet = evidence.discovery(
        run,
        through=through,
        draft=[r["hypothesis"] for r in recent],
        memory=memory,
        study_name=study_name,
        as_of=as_of,
        prior=prior,
    )
    if stalls >= 2:
        mode = "pivot"
    elif stalls:
        mode = "diagnose"
    elif any(r["id"] == leader["trial"] and r["outcome"] == "win" for r in recent):
        mode = "refine"
    else:
        mode = "verify"
    labels = {
        "win": "supported",
        "regression": "contradicted",
        "mixed": "unresolved",
        "incomplete": "incomplete",
    }
    beliefs = {name: [] for name in labels.values()}
    for row in earlier:
        beliefs[labels[row["outcome"]]].append(row["id"])
    reference = rows[1]["validation"]["score"]
    valid = leader["validation"]
    delta = leader["gain"] - rows[1]["gain"]
    minimum = challenge.margin(task.metric, reference)
    card = packet["combined"]
    return {
        "task": task.id,
        "metric": task.metric,
        "remaining": 8 - through,
        "leader": leader["trial"],
        "leader_score": valid["score"],
        "gap_to_margin": minimum - delta,
        "stalls": stalls,
        "mode": mode,
        "beliefs": beliefs,
        "history": earlier,
        "tested_tags": sorted({tag for row in earlier for tag in row["patterns"]}),
        "external_review": packet["trigger"],
        "packet_id": card["packet_id"] if card else None,
        "offers": [
            {
                "axis": c["axis"],
                "value": c["value"],
                "paper": c["paper"],
                "insight": c["guidance"],
                "limit": c["evidence"][0]["limit"],
            }
            for c in card["candidates"]
        ]
        if card
        else [],
        "donors": {
            k: v for k, v in packet["observations"].items() if k.startswith("D")
        },
    }


def check_pair(packet, *, trial, diagnosis, contrast, transfer=""):
    """Require a recent observation and a distinct falsifiable comparison."""
    if type(trial) is not int or trial not in [r["id"] for r in packet["history"][-2:]]:
        raise ValueError("Cite a trial in the last completed pair")
    for value in (diagnosis, contrast):
        if not isinstance(value, str) or len(value.strip()) < 12:
            raise ValueError("Describe the diagnosis and the planned contrast")
    if diagnosis.strip().casefold() == contrast.strip().casefold():
        raise ValueError("Explain what the comparison will resolve")
    if not isinstance(transfer, str) or (
        len(transfer.strip()) < 12
        if packet["external_review"]
        else bool(transfer.strip())
    ):
        raise ValueError(
            "Document the use or rejection of external evidence only on a stall"
        )
    return {
        "trial": trial,
        "diagnosis": diagnosis,
        "contrast": contrast,
        "transfer": transfer,
    }


def plan_order(packet, *, independent, diagnosis, alternatives=(), review=None):
    """Reorder the independent pool by diagnosis, then gate at most one external idea."""
    if (
        len(packet["draft"]) != 5
        or not isinstance(independent, str)
        or sorted(independent) != list("12345")
    ):
        raise ValueError("Rank all five independent proposals exactly once")
    if not isinstance(diagnosis, str) or len(diagnosis.strip()) < 12:
        raise ValueError("Explain the bottleneck behind the independent ordering")
    revised = dict(packet, draft=[packet["draft"][int(c) - 1] for c in independent])
    choice = rank(revised, alternatives, review=review)
    order = [
        "P" + independent[int(c[1:]) - 1] if c.startswith("P") else c
        for c in choice["order"]
    ]
    return {"order": order, "basis": choice["basis"], "diagnosis": diagnosis}
