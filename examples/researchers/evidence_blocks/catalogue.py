"""Plan-aware ranking with a finite menu of source-bound implementations.

Recall can see the implementation contract. It cannot choose a program for
execution. An independent author can provide the comparison arm under the
same one-block, two-attachment and sixth-edit limits.
"""

from copy import deepcopy
from functools import partial

from .. import agent, planning, reserve
from . import events, fallback, probe, slate
from .pins import CATALOGUE_PINS


def blocks(state):
    interface = state["family"], tuple(state["input"])
    if state["metric"] == "ndcg@10":
        if interface == ("gr", (12, 20)):
            return events.BLOCKS
        if interface == ("dnn", (16, 8)):
            return slate.BLOCKS
    raise ValueError("Expected the DNN or GR discovery interface")


def question(state, independent):
    """Expose the applicable implementation choices, without source or scores."""
    options = blocks(state)
    anchors = sorted({b.card for b in options})
    guide = "\n".join(f"{b.card} + {b.name} | {b.description}" for b in options)
    return (
        "Find support for a concrete architecture change. The following local "
        "implementations are untested hypotheses. Each line lists a general paper "
        "anchor, a separate mechanism ID with its own source, and a local adaptation. "
        "Retrieve BOTH IDs of the best relevant pair if supported. Keep only sources "
        "needed for this comparison. A related paper alone cannot enable a block. "
        "Abstain when the catalogue misses the task.\n"
        + guide
        + "\n"
        + planning.question(state, independent, anchors)
    )


def prepare(task, state, drafts, *, decide, memory=None, independent=None):
    """Prepare one challenger with up to two distinct attachments."""
    if (memory is None) == (independent is None):
        raise ValueError("Choose exactly one source for the challenger")
    options = blocks(state)
    if task.family != state["family"] or state["through"] != 2 or len(drafts) != 2:
        raise ValueError("Expected the matching opening pair")
    check = partial(probe, task)
    if memory is None:
        bank = reserve.Bank(
            state["problem"], agent.program_key(state["leader"]["source"]), {}, {}
        )
        return fallback.offer(bank, state, drafts, independent, decide, check)
    return reserve.prepare(
        state,
        drafts,
        blocks=options,
        memory=memory,
        decide=decide,
        check=check,
        record_hashes=CATALOGUE_PINS,
        catalogue_question=question,
    )


def run(
    task_id, *, draft, decide, memory=None, independent=None, compose_after_four=False
):
    """Protect five independent edits. Rank the final backup before edit five."""
    from benchmark.autoresearch import challenge, engine, study

    from .. import agent_run

    task = engine.TASKS[task_id]
    if task.suite != "discovery" or task.family not in ("gr", "dnn"):
        raise ValueError("Expected DNN or GR Hard Discovery")
    session = challenge.start(task)
    names = ["incumbent"]
    decisions = []
    for turn in range(3):
        state, released = agent_run._state(session, names, [], diagnostics=turn == 0)
        pair = tuple(draft(task_id, deepcopy(released)))
        if len(pair) != 2:
            raise ValueError("Expected two proposals")
        trace = {"drafts": deepcopy(list(pair))}
        if turn == 0:
            opening = deepcopy(pair)
            bank = prepare(
                task, state, pair, decide=decide, memory=memory, independent=independent
            )
            trace["opening"] = bank.trace
        if turn == 2:
            if compose_after_four:
                from . import composition

                pair, trace["review"] = composition.select(
                    task, bank, state, opening, pair, decide=decide
                )
            else:
                pair, trace["review"] = reserve.select(bank, state, pair, decide=decide)
        for proposal in pair:
            trial = study.attempt(
                session, {"source": proposal["source"]}, proposal["hypothesis"]
            )
            if not trial.get("eligible"):
                error = trial.get("error", "")
                if not error.startswith("TimeoutError:"):
                    raise ValueError(f"Ineligible trial {trial['trial']}: {error}")
                trace.setdefault("timeouts", []).append(trial["trial"])
            names.append(proposal["idea"])
        decisions.append(trace)
    challenge.check(session, require_edit=True)
    study.lock(session)
    study.check_lock(session)
    return {"run": session, "decisions": decisions}
