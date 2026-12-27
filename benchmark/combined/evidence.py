"""Build evidence-gated ranking packets without revealing any new outcomes."""

from benchmark.autoresearch import challenge
from modelgrove.memory.selective import consecutive_misses, lessons, _terms

from .discovery import review
from .selective import history, idea


def _donors(db, family, study_name, snapshot, task, question, draft):
    if db is None:
        return {}
    records = lessons(db, dataset=task, model=family, study=study_name, as_of=snapshot)
    tags = set().union(*(idea(d)["patterns"] for d in draft))
    words = _terms(question + " " + " ".join(draft))

    def key(row):
        return (
            -len(words & _terms(row["hypothesis"])),
            -len(tags.intersection(row["patterns"])),
            row["ids"][0],
        )

    result = {}
    # Include counterexamples, and do not give a prolific donor extra slots.
    for outcome in ("win", "regression"):
        seen = set()
        for row in sorted(records, key=key):
            if row["outcome"] != outcome or row["dataset"] in seen:
                continue
            if not (
                tags.intersection(row["patterns"])
                or len(words & _terms(row["hypothesis"])) >= 2
            ):
                continue
            seen.add(row["dataset"])
            result[f"D{len(result) + 1}"] = row
            if len(seen) == 2:
                break
    return result


def plan(
    *,
    task,
    family,
    question,
    draft,
    outcomes,
    track,
    memory=None,
    study_name=None,
    as_of=None,
):
    """Use prior first-choice hits for this policy and family only."""
    if len(draft) != 5 or track not in ("quality", "performance"):
        raise ValueError("Expected five proposals and a known objective")
    misses = consecutive_misses(outcomes)
    obs = {}
    if misses >= 2 and track == "quality":
        obs = _donors(memory, family, study_name, as_of, task, question, draft)
    return dict(
        task=task,
        question=question,
        draft=list(draft),
        trigger=misses >= 2,
        observations=obs,
    )


def discovery(
    run, *, through, draft, memory=None, study_name=None, as_of=None, prior=()
):
    """Compare the last pair to its entering leader. Never read validation for the draft."""
    if len(draft) != 2:
        raise ValueError("Expected two proposed experiments")
    task, stalls, rows = history(run, through)
    obs = {}
    guidance = None
    if stalls:
        guidance = review(run, through=through, prior=prior)
        for row in rows:
            if row["outcome"] == "incomplete":
                continue
            ref = run["trials"][row["reference"] - 1]["validation"]["score"]
            obs[f"T{row['id']}"] = dict(
                row,
                dataset=task.id,
                metric=task.metric,
                minimum=challenge.margin(task.metric, ref),
            )
        if memory is not None:
            if type(as_of) is not int or any(
                t.step > through
                for t in memory.records(
                    model=task.family, study=study_name, as_of=as_of
                )
            ):
                raise ValueError("Use the released round snapshot")
            obs.update(
                _donors(
                    memory, task.family, study_name, as_of, task.id, task.problem, draft
                )
            )
    return dict(
        task=task.id,
        question=task.problem,
        draft=list(draft),
        trigger=bool(stalls),
        observations=obs,
        combined=guidance,
    )
