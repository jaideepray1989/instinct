"""Blind decisions about a fixed challenger and a pair of interventions.

All gains are oriented so positive is better. One unit is a 1% reduction
in loss or RMSE, or a 0.002 absolute gain in accuracy or NDCG.
"""

from collections.abc import Mapping
from math import isfinite

# Keep each editable instruction next to its executable decision rule.
_CHALLENGER = "Pilot the fixed challenger. "
_REVIEW = {
    _CHALLENGER + "Require a top-two rank and a gain above 1 unit.": (
        lambda rank, gain: rank <= 2 and gain > 1
    ),
    _CHALLENGER + "Require first place and a gain above 1 unit.": (
        lambda rank, gain: rank == 1 and gain > 1
    ),
    _CHALLENGER
    + "Require a gain above 0.5 units in first place or above 2 units otherwise.": (
        lambda rank, gain: gain > (0.5 if rank == 1 else 2)
    ),
    _CHALLENGER
    + "Require a gain above 1.5 units in the top two or above 3 units otherwise.": (
        lambda rank, gain: gain > (1.5 if rank <= 2 else 3)
    ),
    _CHALLENGER
    + "Require a gain above 0.5 units plus 0.25 units per higher-ranked option.": (
        lambda rank, gain: gain > 0.5 + 0.25 * (rank - 1)
    ),
    _CHALLENGER
    + "Require a gain above 1 unit plus 0.5 units per higher-ranked option.": (
        lambda rank, gain: gain > 1 + 0.5 * (rank - 1)
    ),
}
REVIEW_TOOLS = tuple(_REVIEW)


def _check_order(env):
    if any(type(i) is not int for i in env.order) or sorted(env.order) != list(
        range(1, len(env.options) + 1)
    ):
        raise ValueError("Expected a one-based ranking of all options")


def _pilot(env, index):
    gain = env.pilot(index)
    if type(gain) not in (float, int) or not isfinite(gain):
        raise ValueError("Expected a finite pilot gain")
    return gain


def review(env, rule) -> bool:
    """Will the generic prompt's first choice clear one unit on fresh data?"""
    if type(rule) is not str or rule not in _REVIEW:
        raise ValueError("Unknown replication review rule")
    _check_order(env)
    if type(env.reference) is not int or env.reference not in env.order:
        raise ValueError("Invalid challenger")
    rank = env.order.index(env.reference) + 1
    return _REVIEW[rule](rank, _pilot(env, env.reference))


def factorial(options) -> tuple[int, tuple[int, int]]:
    """Identify joint and both singles (in menu order), excluding the incumbent."""
    if len(options) != 3:
        raise ValueError("Expected three factorial options")
    cells = {}
    for i, option in enumerate(options, 1):
        candidate = option.candidate
        config = candidate.get("config") if isinstance(candidate, Mapping) else None
        if not isinstance(config, Mapping) or len(config) != 2:
            raise ValueError("Expected two intervention switches")
        if i == 1:
            a, b = config
        if (
            a not in config
            or b not in config
            or any(value not in ("on", "off") for value in config.values())
        ):
            raise ValueError("Expected the same two on/off switches")
        cells[config[a], config[b]] = i
    if set(cells) != {("on", "on"), ("on", "off"), ("off", "on")}:
        raise ValueError("Expected one joint intervention and two distinct singles")
    joint = cells["on", "on"]
    first, second = sorted((cells["on", "off"], cells["off", "on"]))
    return joint, (first, second)


# Each policy tests only one single. The joint's rank can supply evidence
# about whether it will also beat the single for which no pilot remains.
_HIGHER = "Pilot the joint and Luna's higher-ranked single. "
_LOWER = "Pilot the joint and Luna's lower-ranked single. "
_AUDIT = {
    _HIGHER + "Require the joint to beat that single.": (
        min,
        lambda rank, gain, lead: lead > 0,
    ),
    _HIGHER + "Require the joint to beat that single and the incumbent.": (
        min,
        lambda rank, gain, lead: lead > 0 and gain > 0,
    ),
    _HIGHER
    + "Require the joint to beat that single and outrank the untested single.": (
        min,
        lambda rank, gain, lead: lead > 0 and rank <= 2,
    ),
    _HIGHER
    + "Require a joint lead above 0.25 units in first place or above 1 unit otherwise.": (
        min,
        lambda rank, gain, lead: lead > (0.25 if rank == 1 else 1),
    ),
    _LOWER + "Require the joint to beat that single and outrank the untested single.": (
        max,
        lambda rank, gain, lead: lead > 0 and rank == 1,
    ),
    _LOWER
    + "Require the joint to beat the incumbent and lead that single by over 1 unit.": (
        max,
        lambda rank, gain, lead: gain > 0 and lead > 1,
    ),
}
AUDIT_TOOLS = tuple(_AUDIT)


def audit(env, rule) -> bool:
    """Will the joint intervention strictly beat both singles on fresh data?"""
    if type(rule) is not str or rule not in _AUDIT:
        raise ValueError("Unknown interaction audit rule")
    _check_order(env)
    joint, singles = factorial(env.options)
    choose, decide = _AUDIT[rule]
    comparator = choose(singles, key=env.order.index)
    rank = env.order.index(joint) + 1
    gain = _pilot(env, joint)
    return decide(rank, gain, gain - _pilot(env, comparator))
