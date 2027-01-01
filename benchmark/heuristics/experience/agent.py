"""Experimental policies. Adaptation and the final probe ranking belong to the agent."""

from ..catalog import ARMS, digest
from .rules import RuleMemory, extract, scope


def library(rows):
    """The registry key uses public task and switch descriptions only."""
    sources = {}
    for row in rows:
        key = scope(row)
        source = row["history"], row["metric"]
        if sources.setdefault(key, source) != source:
            raise ValueError("Mismatched history in a mechanism")
    return {key: extract(*source) for key, source in sources.items()}


def _adapt(reflection, plans):
    """Translate both drafts into matched one-switch alternatives before filtering."""
    options = []
    for insight in reflection["evidence"].values():
        i = insight["bit"] - 1
        for arm, value in zip(plans, insight["effect_on"], strict=True):
            edit = arm[:i] + str(1 - int(arm[i])) + arm[i + 1 :]
            direction = value if arm[i] == "0" else -value
            # Discount inconsistent evidence and small sources. This is a
            # priority for experiments, never an estimate of measured accuracy.
            n = insight["sources"]
            priority = direction * (insight["loo"] / 8) * n / (n + 2)
            if insight["conflict"]:
                priority *= 0.5
            options.append(
                {
                    "from": arm,
                    "to": edit,
                    "bit": i + 1,
                    "gain": round(direction, 2),
                    "priority": round(priority, 2),
                    "exceptions": insight["against"],
                    "conflict": insight["conflict"],
                }
            )
    return options


def _eligible(item, plans, selection):
    a, b = item["from"], item["to"]
    if a not in plans or b not in ARMS or (not selection and b == "000"):
        return False
    # Each suggestion must test its stated bit while holding its partners fixed.
    return int(a, 2) ^ int(b, 2) == (4 >> (item["bit"] - 1)) and item["gain"] > 0


def advise(row, plans, bank, policy):
    """Work exclusively on one public, already redacted brief."""
    if "history" in row or policy not in ("rules", "reflection"):
        raise ValueError("Expected a clean row and an extraction policy")
    key = scope(row)
    memory = RuleMemory({key: bank[key]} if key in bank else {})
    read = memory.recall(row, plans)
    result = {**row, "drafts": plans, "rules": bank.get(key, [])}
    if policy == "rules":
        return result
    assessment = memory.reflect(read)
    adapted = _adapt(assessment, plans)
    options = [r for r in adapted if _eligible(r, plans, "scores" in row)]
    result["reflection"] = {
        "review": list(assessment["evidence"].values()),
        "alternatives": options,
        "check": assessment["check"],
    }
    return result


def ballot(brief, first, original):
    """Compare the independent second plan, a repeat and up to two unused edits."""
    eligible = brief["reflection"]["alternatives"]
    chosen = {original, first["arm"]}
    for candidate in sorted(eligible, key=lambda c: (-c["priority"], c["to"])):
        if candidate["to"] not in chosen and candidate["priority"] > 0:
            chosen.add(candidate["to"])
            if len(chosen) == len({original, first["arm"]}) + 2:
                break
    # Avoid marking which proposal is protected. All sources are removed.
    order = sorted(chosen, key=lambda a: digest([brief["cue"], first["arm"], a]))
    return {
        k: v
        for k, v in brief.items()
        if k in ("family", "problem", "axes", "metric", "cue", "rules")
    } | {
        "observation": first,
        "options": dict(zip("ABCD", order)),
    }


def pick(row, order, original):
    if order == "":
        return original
    options = row["options"]
    if type(order) is not str or sorted(order) != sorted(options):
        raise ValueError("Rank every label exactly once or abstain")
    return options[order[0]]
