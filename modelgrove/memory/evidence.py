"""Protect the independently ranked lead while allowing one evidence-backed challenge."""

from dataclasses import dataclass
from math import isfinite
from statistics import mean


@dataclass(frozen=True)
class Challenge:
    """The reviewer's assessment. A citation names a supplied, relevant comparison."""

    option: str
    slot: int
    reason: str
    # Relevant validation examples for the top draft and the competing intervention.
    against: tuple[str, ...] = ()
    support: tuple[str, ...] = ()
    # Verbatim requirement contradicted by the draft, never a soft preference.
    violation: str = ""


def _votes(packet, names, outcome):
    """Collapse correlated edits within a donor and veto contradictory evidence."""
    tasks = set()
    local = False
    for name in names:
        row = packet["observations"][name]
        gains = row["gains"]
        minimum = row["minimum"]
        if (
            len(gains) < 2
            or not all(isfinite(x) for x in gains)
            or not isfinite(minimum)
            or minimum <= 0
        ):
            raise ValueError("Expected paired finite gains and a practical margin")
        if (
            (outcome == "win" and min(gains) <= 0)
            or (outcome == "regression" and max(gains) >= 0)
            or abs(mean(gains)) + 1e-12 < minimum
        ):
            return False
        if row["dataset"] == packet["task"]:
            local = True
        else:
            tasks.add(row["dataset"])
    return local or len(tasks) >= 2


def rank(packet, alternatives=(), *, review=None):
    """Choose only from unscored drafts. An unsupported override is rejected outright.

    P denotes an independent candidate and M denotes a memory candidate.
    Preserve the independent order except for one admissible substitution.
    """
    primary = packet["draft"]
    options = list(alternatives)
    for group in (primary, options):
        if (
            isinstance(group, str)
            or not all(isinstance(x, str) and x.strip() for x in group)
            or len({x.strip().casefold() for x in group}) != len(group)
        ):
            raise ValueError("Expected distinct, nonempty proposals")
    if len(primary) not in (2, 5) or isinstance(alternatives, str):
        raise ValueError("Use a pair of experiments or five ranked plans")
    order = [f"P{i + 1}" for i in range(len(primary))]

    def decision(basis):
        return dict(order=order, basis=basis)

    if not packet["trigger"]:
        if review is not None or options:
            raise ValueError("No review before the trigger")
        return decision("independent")
    if review is None:
        return decision("abstain")
    if (
        not isinstance(review, Challenge)
        or type(review.slot) is not int
        or not 1 <= review.slot <= len(order)
        or not isinstance(review.reason, str)
        or len(review.reason.strip()) < 15
    ):
        raise ValueError("Explain the intervention and give a valid slot")
    available = {f"M{i + 1}": x for i, x in enumerate(options)}
    if review.option not in available:
        raise ValueError("Unknown challenger")
    if available[review.option].strip().casefold() in {
        p.strip().casefold() for p in primary
    }:
        raise ValueError("Challenger duplicates an independent proposal")
    ids = [*review.against, *review.support]
    if len(set(ids)) != len(ids) or not set(ids) <= packet["observations"].keys():
        raise ValueError("Cite distinct released measurements")
    if review.violation and (
        not isinstance(review.violation, str)
        or len(review.violation.strip()) < 8
        or review.violation not in packet["question"]
    ):
        raise ValueError("Quote the violated requirement exactly")
    if review.slot != 1:
        if review.violation or ids:
            raise ValueError("Use override evidence only for a lead challenge")
        order[review.slot - 1] = review.option
        return decision("alternative")
    if review.violation:
        order[0] = review.option
        return decision("constraint")
    if not (
        _votes(packet, review.against, "regression")
        or _votes(packet, review.support, "win")
    ):
        return decision("protected")
    order.insert(0, review.option)
    order.pop()
    return decision("measured")
