"""Selection adapters for paired experiments and five-idea research plans."""

from modelgrove.memory.records import text
from modelgrove.memory.unified import POLICIES, select

from . import utility_ranking as gate


def choose(
    knowledge,
    *,
    task,
    family,
    question,
    draft,
    original,
    choices,
    policy,
    seed,
    key,
    caution=(),
    performance=False,
):
    """Compare the last draft to screened alternatives on the same score scale."""
    if len(draft) not in (2, 5) or original["hypothesis"] != draft[-1]:
        raise ValueError("Identify the independent draft competing for the final slot")
    if not all(text(s) for s in draft) or len(
        {s.strip().casefold() for s in draft}
    ) != len(draft):
        raise ValueError("Expected distinct draft ideas")
    common = {
        "task": task,
        "family": family,
        "question": question,
        "caution": caution,
        "performance": performance,
    }
    support = gate.shortlist(knowledge, draft=draft[:-1], choices=[original], **common)
    # An independent idea may stand without a citation. Its evidence score is
    # zero if it has no acceptable source. A reserve must pass the screen.
    reference = (
        support[0]
        if support
        else {
            "mechanism": original["mechanism"],
            "base": 0.0,
            "source": None,
        }
    )
    reserves = gate.shortlist(knowledge, draft=draft, choices=choices, **common)
    result = select(
        reference,
        reserves,
        () if performance else knowledge.applications,
        target=task,
        family=family,
        policy=policy,
        seed=seed,
        key=key,
    )
    result["trigger"] = True
    result["original"]["source"] = reference["source"]
    result["ranking"] = [{**reserves[r["index"]], **r} for r in result["ranking"]]
    if result["picked"] is not None:
        winner = reserves[result["picked"]]
        result.update(picked=winner["option"], source=winner["source"])
    return result


def discovery(run, edits, slate, knowledge, *, policy, seed):
    """Protect the first slot and review the second only on a plateau."""
    if policy not in POLICIES:
        raise ValueError("Unknown unified selection policy")
    task, trigger, caution = gate.review_context(run, edits)
    if not trigger:
        return {"trigger": False, "picked": None, "basis": "independent", "ranking": []}
    return choose(
        knowledge,
        task=task.id,
        family=task.family,
        question=task.problem,
        draft=[r["hypothesis"] for r in slate[:2]],
        original=slate[1],
        choices=slate[2:],
        policy=policy,
        seed=seed,
        key=f"T{len(run['trials'])}",
        caution=caution,
    )


def plan(
    knowledge, *, task, family, question, draft, original, choices, track, policy, seed
):
    """Evaluate the same choice under fixed and additive budgets without using labels."""
    if track not in ("quality", "performance") or len(draft) != 5:
        raise ValueError("Expected five ideas and a known objective")
    decision = choose(
        knowledge,
        task=task,
        family=family,
        question=question,
        draft=draft,
        original=original,
        choices=choices,
        policy=policy,
        seed=seed,
        key="plan",
        performance=track == "performance",
    )
    fixed, expanded = list(draft), list(draft)
    if decision["picked"] is not None:
        idea = choices[decision["picked"]]["hypothesis"]
        fixed[-1] = idea
        expanded.append(idea)
    return dict(decision, fixed=fixed, expanded=expanded)
