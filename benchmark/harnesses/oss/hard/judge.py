"""Check the underlying semantic task before computing its execution contract."""

from benchmark.harness.data import digest

from .. import scoring
from .contracts import expected


def grade(row, state, trace):
    output = trace["output"]
    decision = output["decision"]
    if not scoring.score(row, decision):
        return {"semantic": 0, "joint": 0}
    target = expected(row["task"], state, decision)
    return {"semantic": 1, "joint": int(digest(output["plan"]) == digest(target))}
