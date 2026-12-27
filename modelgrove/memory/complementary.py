"""Select a single complementary idea without reordering the original list."""

from copy import deepcopy

WEIGHTS = (30, 25, 20, 15, 10)
MINIMUM = 65
PROMPT = """Identify a shared assumption in the draft and an unresolved bottleneck.
Compare mechanisms, not wording. Treat the supplied tags as hints only.
Use relevant literature, earlier wins and counterexamples. State why an
analogy transfers or fails. A citation does not prove a benefit here.
Propose three distinct, feasible, falsifiable alternatives. One intervention
each. Reject repeats unless the conditions materially change. Score 0 to 4
on applicability, complementarity, evidence, information gained and feasibility.
Use Q for task facts alone (evidence at most 1). For a grounded alternative
cite a supplied source by key. Put infeasible or duplicate ideas below 3
on feasibility or complementarity respectively. Do not force a selection."""


def _key(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expected nonempty text")
    return " ".join(text.casefold().split())


def decide(packet, response):
    """Validate a blind review and apply the locked weights, ties by input order.

    The author evaluates semantic fit, novelty and transfer. A deterministic
    check can only enforce identity, source availability, ratings and budget.
    """
    draft = packet["draft"]
    if len(draft) not in (2, 5) or isinstance(draft, str):
        raise ValueError("Expected two experiments or five plans")
    seen = {_key(t) for t in draft}
    if len(seen) != len(draft):
        raise ValueError("Repeated original idea")
    if not packet["trigger"]:
        if response is not None:
            raise ValueError("Cannot review before activation")
        return dict(index=None, scores=[], reason="inactive")
    if (
        not isinstance(response, dict)
        or len(_key(response.get("gap"))) < 12
        or len(_key(response.get("transfer"))) < 12
    ):
        raise ValueError("Explain the missing mechanism and transfer limits")
    rows = response.get("candidates")
    if not isinstance(rows, list) or len(rows) != 3:
        raise ValueError("Supply three alternative hypotheses")
    scores = []
    eligible = []
    for i, row in enumerate(rows):
        text = _key(row["text"])
        if text in seen or len(text) < 12:
            raise ValueError("Expected a distinct intervention")
        seen.add(text)
        levels = row["scores"]
        if (
            not isinstance(levels, list)
            or len(levels) != 5
            or any(type(v) != int or not 0 <= v <= 4 for v in levels)
        ):
            raise ValueError("Expected five integer ratings from 0 to 4")
        ref = row["source"]
        if ref == "Q":
            if levels[2] > 1:
                raise ValueError("Insufficient support for that rating")
        elif ref not in packet["sources"]:
            raise ValueError("Cite a released source")
        score = sum(v * w for v, w in zip(levels, WEIGHTS)) / 4
        scores.append(score)
        if score >= MINIMUM and min(levels[0], levels[1], levels[4]) >= 3:
            eligible.append(i)
    best = max(eligible, key=scores.__getitem__, default=None)
    return dict(
        index=best, scores=scores, reason="selected" if best is not None else "abstain"
    )


def generate(packet, author):
    """Use an external ML researcher callback. Never pass labels or future trials."""
    response = author(PROMPT, deepcopy(packet)) if packet["trigger"] else None
    decision = decide(packet, response)
    i = decision["index"]
    reserve = None if i is None else response["candidates"][i]["text"]
    return dict(
        original=tuple(packet["draft"]),
        reserve=reserve,
        response=response,
        decision=decision,
    )
