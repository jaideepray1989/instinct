"""Decode harmless JSON wrappers before the policy sees a model proposal.

Only the public task ID and raw reply are available here. Never pick a value
from competing alternatives, look up a tool result or consult a reference.
"""

VERSION = "schema-1"

# The second field is always an integer. The first field can be a vector,
# even when the model proposes just one tag, lane or workspace.
_FIRST = {
    "bfcl-arguments": list,
    "bfcl-router": int,
    "bfcl-parallel": list,
    "bfcl-relevance": list,
    "api-bank-dialogue": str,
    "when2call-clarify": int,
}


def _single(value, kind):
    return isinstance(value, list) and len(value) == 1 and type(value[0]) is kind


def valid_plan(task, plan):
    """Check types only. IDs, argument counts, ordering and arithmetic are graded later."""
    return (
        isinstance(plan, list)
        and len(plan) == 2
        and type(plan[0]) is _FIRST[task]
        and (not isinstance(plan[0], list) or all(type(i) is int for i in plan[0]))
        and type(plan[1]) is int
    )


def _call_payload(value):
    # Triage requests only an action. Some replies also supply that call.
    return (
        _single(value, list)
        and len(value[0]) == 2
        and type(value[0][0]) is int
        and value[0][0] > 0
        and isinstance(value[0][1], dict)
    )


def normalize(task, reply):
    """Return the canonical reply and a tuple of structural edits. Keep raw inputs intact."""
    edits = []
    if (
        task == "when2call-clarify"
        and len(reply) == 5
        and reply[2] == "call"
        and _call_payload(reply[3])
    ):
        edits.append("redundant call")
    elif len(reply) != 4:
        return reply, ()

    plan = reply[-1]
    if _single(plan, list):
        plan = plan[0]
        edits.append("wrapped pair")
    if not isinstance(plan, list) or len(plan) != 2:
        return reply, ()

    first, second = plan
    if _FIRST[task] is not list and _single(first, _FIRST[task]):
        first = first[0]
        edits.append("wrapped first field")
    if _single(second, int):
        second = second[0]
        edits.append("wrapped second field")

    pair = [first, second]
    if not edits or not valid_plan(task, pair):
        return reply, ()
    return [*reply[:3], pair], tuple(edits)
