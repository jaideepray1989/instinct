"""Small, deterministic memory gates. Caller supplies only prior, released observations."""

import re
from collections import defaultdict
from statistics import mean


def _terms(hypothesis):
    stop = {
        "should",
        "could",
        "than",
        "from",
        "with",
        "will",
        "against",
        "this",
        "higher",
        "lower",
        "validation",
        "would",
        "count",
        "improve",
        "reduce",
        "scores",
        "score",
        "model",
        "after",
        "better",
    }
    return set(re.findall(r"[a-z]{4,}", hypothesis.casefold())) - stop


def _similar(left, right):
    a, b = _terms(left["hypothesis"]), _terms(right["hypothesis"])
    tags = set(left["patterns"]) & set(right["patterns"])
    return bool(tags) or len(a & b) >= 2 and len(a & b) / max(1, len(a | b)) >= 0.2


def screen(draft, failures):
    """A repeat of a failed local edit requires a change or an explicit justification."""
    return [
        x["id"]
        for x in failures
        if x["outcome"] in {"regression", "incomplete"} and _similar(draft, x)
    ]


def gate(stalls, *, policy, suite):
    """Return the intervention before seeing the next outcome."""
    if policy not in ("selective", "full") or suite not in ("discovery", "plans"):
        raise ValueError("Unknown policy or suite")
    if type(stalls) is not int or stalls < 0:
        raise ValueError("Expected a count of consecutive stalls")
    threshold = 1 if suite == "discovery" else 2
    if policy == "full" and stalls > threshold:
        return "explore"
    return "diagnose" if stalls >= threshold else "screen"


def lessons(memory, *, dataset, model, study, as_of):
    """Extract paired observations, keeping study, task, exposure and time boundaries."""
    from .analysis import groups
    from .experience import _comparison
    from .records import text

    if not all(text(t) for t in (dataset, model, study)) or type(as_of) is not int:
        raise ValueError("Supply the target, family, study and ledger snapshot")
    result = []
    for pairs in groups(
        memory, study=study, model=model, as_of=as_of, exclude_dataset=dataset
    ):
        t = pairs[0][0]
        if any(
            v.strip().casefold() == dataset.strip().casefold()
            for v in [t.dataset, *t.exposure]
        ):
            continue
        item = _comparison(pairs)
        if item and item["outcome"] != "incomplete":
            result.append(item)
    return result


def cautions(draft, peers):
    """Suggest a check only for a mechanism with independent, net-negative donors."""
    votes = defaultdict(lambda: defaultdict(list))
    for item in peers:
        for tag in set(item["patterns"]) & set(draft["patterns"]):
            votes[tag][item["dataset"]].append(
                {"regression": -1, "mixed": 0, "win": 1}[item["outcome"]]
            )
    result = []
    for tag, by_task in sorted(votes.items()):
        adverse = sorted(k for k, v in by_task.items() if mean(v) < 0)
        favorable = sorted(k for k, v in by_task.items() if mean(v) > 0)
        if len(adverse) >= 2 and len(adverse) > len(favorable):
            result.append({"pattern": tag, "adverse": adverse, "favorable": favorable})
    return result


def retrieve(mode, context, peers, question):
    """At a stall prefer matched contrasts. At exhaustion prefer disjoint mechanisms."""
    if mode == "screen":
        return []
    if mode not in ("diagnose", "explore"):
        raise ValueError("Unknown intervention")
    used = {tag for row in context for tag in row["patterns"]}
    words = _terms(question)
    ranked = sorted(
        peers, key=lambda row: (-len(words & _terms(row["hypothesis"])), row["ids"][0])
    )
    if mode == "explore":
        return [
            r
            for r in ranked
            if r["outcome"] == "win"
            and r["patterns"]
            and used.isdisjoint(r["patterns"])
        ][:1]
    matches = [r for r in ranked if any(_similar(r, c) for c in context)]
    return [
        next(r for r in matches if r["outcome"] == outcome)
        for outcome in ("regression", "win")
        if any(r["outcome"] == outcome for r in matches)
    ]


def consecutive_misses(outcomes):
    """Count trailing misses in a single family's already routed results."""
    length = 0
    for hit in outcomes:
        if type(hit) is not bool:
            raise ValueError("Supply prior first-choice hits as booleans")
        length = 0 if hit else length + 1
    return length


def plan_route(outcomes, *, policy, warnings=()):
    """Choose a plan before grading it. No knowledge of the current result is needed."""
    misses = consecutive_misses(outcomes)
    if policy == "plain":
        return "plain"
    if policy == "plateau":
        return "plateau" if misses >= 2 else "plain"
    mode = gate(misses, policy=policy, suite="plans")
    if mode == "screen" and not any(warnings):
        return "plain"
    return mode


def require_retest(alerts, reason=""):
    """Gate a submission on a written explanation. The operator reviews its substance."""
    if any(alerts) and (not isinstance(reason, str) or len(reason.strip()) < 15):
        raise ValueError("Revise this repeat or explain which conditions changed")
