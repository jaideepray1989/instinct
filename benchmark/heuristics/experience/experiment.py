"""Rebuild every exposed packet and bind the locked decisions to its transcript."""

from .. import protocol as p
from ..catalog import ARMS, digest
from ..validation import require
from .agent import advise, ballot, library, pick

POLICIES = ("rules", "reflection", "ranked")
PHASES = ("draft", "plan", "probe", "lock", "shortlist", "select")


def _drafts(answers, rows, selection):
    require(
        isinstance(answers, dict) and rows.keys() == answers.keys(),
        "Expected all draft rows",
    )
    menu = ARMS if selection else ARMS[1:]
    for code, plans in answers.items():
        require(
            isinstance(plans, list)
            and len(plans) == 2
            and all(isinstance(a, str) and a in menu for a in plans)
            and plans[0] != plans[1],
            f"Expected two distinct draft arms for {code}",
        )


def _brief(panel, state):
    packet = p.packet(panel, state)
    bank = library(packet["rows"].values())
    for row in packet["rows"].values():
        row.pop("history")
    return packet["rows"], bank


def _advice(rows, bank, plans, policy):
    return {code: advise(row, plans[code], bank, policy) for code, row in rows.items()}


def _base(panel, mode, draw):
    state = p.start(panel, 8, "raw", draw)
    for index in (0, 1):
        rows, bank = _brief(panel, state)
        stage = "shortlist" if index else "draft"
        proposals = yield {"stage": stage, "rows": rows}
        _drafts(proposals, rows, index == 1)
        packet = {
            "stage": "select" if index else "plan",
            "rows": _advice(rows, bank, proposals, mode),
        }
        response = yield packet
        state = p.advance(state, response)
        if not index:
            for _ in range(2):
                response = yield p.packet(panel, state)
                state = p.advance(state, response)
    return state


def _ranked(panel, draw, parent):
    require(
        parent and parent["policy"] == "reflection" and parent["draw"] == draw,
        "Wrong reflection draw",
    )
    original = replay(panel, parent)
    state = p.start(panel, 8, "raw", draw)
    rows, bank = _brief(panel, state)
    advice = _advice(rows, bank, parent["answers"][0], "reflection")
    plan, probe, lock, selection = original["rounds"]
    state = p.advance(state, plan)
    observed = p.packet(panel, state)["rows"]
    ballots = {
        key: ballot(advice[key], obs[0], probe[key]) for key, obs in observed.items()
    }
    votes = yield {"stage": "rank", "rows": ballots}
    require(
        isinstance(votes, dict) and votes.keys() == ballots.keys(),
        "Expected every vote",
    )
    chosen = {c: pick(b, votes[c], probe[c]) for c, b in ballots.items()}
    state = p.advance(state, chosen)
    changed = {
        c: obs
        for c, obs in p.packet(panel, state)["rows"].items()
        if chosen[c] != probe[c]
    }
    new = {}
    if changed:
        new = yield {"stage": "lock", "rows": changed}
        require(
            isinstance(new, dict) and new.keys() == changed.keys(),
            "Lock only changed rows",
        )
    state = p.advance(state, {**lock, **new})
    return p.advance(state, selection)


def drive(panel, policy, draw, answers, parent=None):
    """Accept a response prefix. Return the next public packet or a completed lock."""
    require(
        policy in POLICIES and (policy == "ranked") == bool(parent),
        "Wrong policy or parent",
    )
    require(isinstance(answers, list), "Expected ordered batches")
    it = _ranked(panel, draw, parent) if parent else _base(panel, policy, draw)
    packets = []
    try:
        packet = next(it)
        for reply in answers:
            packets.append(digest(packet))
            packet = it.send(reply)
    except StopIteration as done:
        require(len(packets) == len(answers), "Extra decision after completion")
        state = done.value
        p.verify(panel, state)
        record = {
            "policy": policy,
            "draw": draw,
            "answers": answers,
            "packets": packets,
            "parent": parent["commitment"] if parent else None,
            "lock": state["commitment"],
        }
        record["commitment"] = digest(record)
        return None, record, state
    return packet, None, None


def replay(panel, record, parent=None):
    _, rebuilt, state = drive(
        panel, record["policy"], record["draw"], record["answers"], parent
    )
    require(
        rebuilt is not None and record == rebuilt, "Changed or incomplete memory study"
    )
    return state
