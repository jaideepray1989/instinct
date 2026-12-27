"""Build blind, gap-directed research packets from validation-only memory."""

import json
from functools import lru_cache

from benchmark.paper_memory.retrieval import CARDS, LABELS
from modelgrove.memory.analysis import groups
from modelgrove.memory.coverage import coverage
from modelgrove.memory.experience import _comparison
from modelgrove.memory.transfer import retrieve
from .selective import history


@lru_cache(maxsize=1)
def _papers():
    return tuple(json.loads(line) for line in CARDS.read_text().splitlines())


def _examples(memory, study, as_of, through=None):
    if memory is None:
        return
    if not study or type(as_of) is not int or not 0 <= as_of <= memory.snapshot():
        raise ValueError("Supply the evidence study and a released snapshot")
    for pairs in groups(memory, study=study, as_of=as_of):
        t = pairs[0][0]
        if through is not None and t.step > through:
            raise ValueError("Later rounds cannot inform an earlier decision")
        row = _comparison(pairs)
        if row and row["outcome"] in ("win", "regression"):
            yield dict(
                row,
                family=t.model,
                exposure=list(t.exposure),
                question=t.conditions.get("problem", ""),
            )


def _packet(task, family, question, draft, earlier, observations, excluded):
    profile = coverage(draft, [r["hypothesis"] for r in earlier])
    target = task.strip().casefold()
    allowed = [
        row
        for row in observations
        if all(
            v.strip().casefold() != target for v in (row["dataset"], *row["exposure"])
        )
    ]
    sources = retrieve(question, family, profile, _papers(), allowed, excluded=excluded)
    for row in earlier:
        if row["outcome"] != "incomplete":
            sources[f"T{row['id']}"] = row
    return dict(
        task=task,
        question=question,
        family=family,
        trigger=True,
        draft=list(draft),
        coverage=profile,
        sources=sources,
    )


def plan(
    *,
    task,
    family,
    question,
    draft,
    track,
    memory=None,
    study=None,
    as_of=None,
    excluded=(),
):
    """Inspect every locked draft. Performance plans cannot cite quality measurements."""
    if (
        len(draft) != 5
        or isinstance(draft, str)
        or track not in ("quality", "performance")
        or family not in LABELS
    ):
        raise ValueError("Supply five plans, a track and a retrieval family")
    examples = _examples(memory, study, as_of) if track == "quality" else ()
    return _packet(task, family, question, draft, [], examples, excluded)


def discovery(run, *, through, draft, memory=None, study=None, as_of=None):
    """Only offer the exploratory slot after a stalled validation pair."""
    if through not in (4, 6) or len(draft) != 2 or isinstance(draft, str):
        raise ValueError("Supply the next pair after four or six trials")
    task, stalls, earlier = history(run, through)
    if not stalls:
        return dict(task=task.id, draft=list(draft), trigger=False, sources={})
    return _packet(
        task.id,
        task.family,
        task.problem,
        draft,
        earlier,
        _examples(memory, study, as_of, through),
        (),
    )
