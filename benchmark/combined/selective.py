"""Selective memory for Discovery and one-shot research plans."""

from benchmark.autoresearch import challenge, study
from benchmark.autoresearch.experience import patterns
from modelgrove.memory.experience import paired_outcome
from modelgrove.memory.selective import cautions, gate, lessons, retrieve, screen

from .discovery import review


def idea(hypothesis):
    return {"hypothesis": hypothesis, "patterns": patterns(hypothesis)}


def history(run, through):
    """Reconstruct earlier results against the leader entering each two-edit batch."""
    if (
        type(through) is not int
        or through not in (2, 4, 6)
        or len(run["trials"]) < through
    ):
        raise ValueError(
            "Expected two fixed trials and zero, one or two complete pairs"
        )
    trials = run["trials"][:through]
    task = challenge.check(dict(run, trials=trials))
    earlier = []
    stalls = 0
    for start in range(2, through, 2):
        base = study.best_trial(task, trials[:start])
        best = study.best_trial(task, trials[: start + 2])
        minimum = challenge.margin(task.metric, base["validation"]["score"])
        stalls = stalls + 1 if best["gain"] - base["gain"] + 1e-12 < minimum else 0
        for row in trials[start : start + 2]:
            changes = []
            if "validation" in row:
                sign = 1 if task.metric == "ndcg@10" else -1
                changes = [
                    sign * (a["score"] - b["score"])
                    for a, b in zip(
                        row["validation"]["fits"],
                        base["validation"]["fits"],
                        strict=True,
                    )
                ]
            result = paired_outcome(
                changes,
                minimum,
                expected=len(base["validation"]["fits"]),
                distinct_seeds=len(
                    {f["seed"] for f in row.get("validation", {}).get("fits", [])}
                ),
            )
            earlier.append(
                dict(
                    **idea(row["hypothesis"]),
                    id=row["trial"],
                    reference=base["trial"],
                    outcome=result,
                    gains=changes,
                )
            )
    return task, stalls, earlier


def discovery(
    run, *, through, policy, memory=None, experience_study=None, as_of=None, prior=()
):
    """Prepare one intervention using only the released Discovery prefix."""
    if memory is None and (experience_study is not None or as_of is not None):
        raise ValueError("A study or snapshot requires an experiment ledger")
    if memory is not None and (
        not isinstance(experience_study, str) or not experience_study.strip()
    ):
        raise ValueError("Select an experience study explicitly")
    task, stalls, earlier = history(run, through)
    mode = gate(stalls, policy=policy, suite="discovery")
    packet = None
    peers = []
    if mode != "screen":
        packet = review(run, through=through, prior=prior)
        if memory is not None:
            if as_of is None:
                as_of = memory.snapshot()
            if any(
                t.step > through
                for t in memory.records(
                    model=task.family, study=experience_study, as_of=as_of
                )
            ):
                raise ValueError("Later rounds are not available at this checkpoint")
            peers = lessons(
                memory,
                dataset=task.id,
                model=task.family,
                study=experience_study,
                as_of=as_of,
            )
    context = (
        earlier if mode == "explore" else [x for x in earlier if x["outcome"] != "win"]
    )
    return {
        "mode": mode,
        "stalls": stalls,
        "history": earlier,
        "combined": packet,
        "examples": retrieve(mode, context, peers, task.problem),
        "snapshot": as_of,
    }


def check_drafts(packet, hypotheses):
    return [screen(idea(h), packet["history"]) for h in hypotheses]


def plans(drafts, *, misses, policy, question, peers):
    mode = gate(misses, policy=policy, suite="plans")
    peers = list(peers)
    context = [idea(h) for h in drafts]
    return {
        "mode": mode,
        "warnings": [cautions(c, peers) for c in context],
        "examples": retrieve(mode, context, peers, question),
    }


def submit_pair(packet, hypotheses, *, retest=""):
    """Screen the actual pair just before fitting and record any retest rationale."""
    from modelgrove.memory.selective import require_retest

    if len(hypotheses) != 2 or not all(
        isinstance(h, str) and h.strip() for h in hypotheses
    ):
        raise ValueError("Supply two hypothesis descriptions")
    warnings = check_drafts(packet, hypotheses)
    require_retest(warnings, retest)
    return {"warnings": warnings, "retest": retest}


def plan_review(drafts, *, outcomes, policy, question, peers):
    """Return the applicable advice given the plain and plateau drafts for this plan."""
    from modelgrove.memory.selective import consecutive_misses, plan_route

    outcomes = list(outcomes)
    misses = consecutive_misses(outcomes)
    mode = gate(misses, policy=policy, suite="plans")
    key = "plain" if mode == "screen" else "plateau"
    if len(drafts[key]) != 5 or len(set(drafts[key])) != 5:
        raise ValueError("Expected five distinct ideas")
    decision = plans(
        drafts[key], misses=misses, policy=policy, question=question, peers=peers
    )
    route = plan_route(outcomes, policy=policy, warnings=decision["warnings"])
    return dict(decision, route=route, draft=drafts[key])


def finalize_plan(decision, ranking, *, reason="", alternative=None):
    """Apply a review without accessing any answer key or measurement.

    The digits refer to the five original ideas. N denotes one new intervention.
    The researcher is responsible for explaining how a proposed pivot differs.
    """
    route = decision["route"]
    if route not in {"plain", "screen", "diagnose", "explore"}:
        raise ValueError("Unknown plan route")
    if (
        not isinstance(ranking, str)
        or len(ranking) != 5
        or len(set(ranking)) != 5
        or not set(ranking) <= set("12345N")
    ):
        raise ValueError("Rank five distinct options from 12345N")
    if route == "plain" and ranking != "12345":
        raise ValueError("Keep the independent draft when no intervention fires")
    if route != "plain" and (not isinstance(reason, str) or not reason.strip()):
        raise ValueError("Explain the decision to keep or revise the draft")
    if route == "explore" and "N" not in ranking:
        raise ValueError("Exhaustion requires a new direction")
    draft = decision["draft"]
    if "N" in ranking:
        if (
            not isinstance(alternative, str)
            or not alternative.strip()
            or alternative.strip().casefold() in {s.strip().casefold() for s in draft}
        ):
            raise ValueError("Supply a distinct alternative")
    elif alternative is not None:
        raise ValueError("Unused alternative")
    return [alternative.strip() if v == "N" else draft[int(v) - 1] for v in ranking]


def demo():
    """Replay a decision using the archived independent Discovery prefixes."""
    import argparse
    import json

    from benchmark.autoresearch.discovery_replay import RESULTS
    from benchmark.autoresearch.experience import records
    from modelgrove import ExperimentMemory

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=("selective", "full"), default="selective")
    parser.add_argument("--task", default="discovery.dnn.compatibility")
    args = parser.parse_args()
    with (RESULTS / "sessions.jsonl").open() as f:
        sessions = [json.loads(line)["independent"] for line in f]
    pool = {s["task"]: s for s in sessions}
    if args.task not in pool:
        parser.error("Unknown Discovery task")
    with ExperimentMemory() as db:
        point = db.ingest(
            t for run in sessions for t in records(run, through=4, study_name="demo")
        )
        p = discovery(
            pool[args.task],
            through=4,
            policy=args.policy,
            memory=db,
            experience_study="demo",
            as_of=point["snapshot"],
        )
        combined = p.pop("combined")
        p["papers"] = [c["paper"] for c in combined["candidates"]] if combined else []
        print(json.dumps(p, indent=2, allow_nan=False))


if __name__ == "__main__":
    demo()
