"""Local semantic matching of proposed calls. This module never executes a call."""

import re
from itertools import permutations


def _equal(actual, expected):
    if isinstance(expected, dict):
        # BFCL nests lists of alternatives inside dictionary-valued arguments.
        return (
            isinstance(actual, dict)
            and expected.keys() == actual.keys()
            and all(
                any(_equal(actual[k], v) for v in choices)
                for k, choices in expected.items()
            )
        )
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(_equal(a, b) for a, b in zip(actual, expected, strict=True))
        )
    if isinstance(expected, str):

        def normalize(text):
            return " ".join(text.casefold().split())

        return isinstance(actual, str) and normalize(actual) == normalize(expected)
    if isinstance(expected, float):
        return type(actual) in (int, float) and expected == actual
    return type(actual) is type(expected) and actual == expected


def _match(tools, call, truth):
    if not isinstance(call, list) or len(call) != 2:
        return False
    index, params = call
    if (
        type(index) is not int
        or not 1 <= index <= len(tools)
        or not isinstance(params, dict)
    ):
        return False
    tool = tools[index - 1]
    name = tool["name"]
    if name not in truth:
        return False
    schema = tool["parameters"]
    allowed = truth[name]
    if not (
        set(schema.get("required", []))
        <= params.keys()
        <= allowed.keys()
        <= schema["properties"].keys()
    ):
        return False
    for k, alternatives in allowed.items():
        if k not in params:
            if "" not in alternatives:
                return False
            continue
        for value in alternatives:
            # In the selected BFCL answers, "" marks permission to omit a key.
            if value == "":
                continue
            # API-Bank records the integer keyword arguments as quoted strings.
            if (
                schema["properties"][k]["type"] == "int"
                and isinstance(value, str)
                and re.fullmatch(r"-?\d+", value)
            ):
                value = int(value)
            if _equal(params[k], value):
                break
        else:
            return False
    return True


def score(row, decision):
    expected = row["target"]
    if isinstance(expected, str):
        return float(decision == expected)
    if not isinstance(decision, list) or len(decision) != len(expected):
        return 0.0
    # At most four reference calls in this panel. A bijection respects duplicates
    # and handles overlapping alternatives for which greedy matching fails.
    return float(
        any(
            all(
                _match(row["tools"], c, t) for c, t in zip(decision, order, strict=True)
            )
            for order in permutations(expected)
        )
    )
