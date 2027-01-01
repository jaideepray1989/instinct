"""An evaluator-owned state machine for a batched JSON participant.

A policy gets only one row of a public packet. Never run participant code here.
Independent selection has its own public view and does not see probe results.
"""

from copy import deepcopy
from random import Random
from statistics import mean

from .catalog import ARMS, HORIZONS, STREAMS, digest, spec, tasks

STAGES = ("plan", "probe", "lock", "select")
SETTINGS = ("raw", "shuffled")


def history(panel, stream, count, setting, draw):
    if type(count) is not int or count not in HORIZONS or setting not in SETTINGS:
        raise ValueError(
            "Expected 0, 2, 4 or 8 earlier cases and raw or shuffled history"
        )
    prior = panel["sources"][stream][:count]
    indices = list(range(count))
    if count and setting == "shuffled":
        # Preserve the complete outcome distribution and sample size. Derange
        # covariates only within the available prefix to prevent future leakage.
        rng = Random(digest([stream, draw, count]))
        while any(i == j for i, j in enumerate(indices)):
            rng.shuffle(indices)
    return [
        {
            "cue": deepcopy(prior[j]["cue"]),
            "scores": [round(mean(v), 7) for v in row["observations"]],
        }
        for j, row in zip(indices, prior, strict=True)
    ]


def codes(draw):
    if type(draw) is not int or draw < 0:
        raise ValueError("Draw must be a nonnegative integer")
    ids = sorted(tasks())
    Random(digest(["order", draw])).shuffle(ids)
    return {f"H{i:02}": tid for i, tid in enumerate(ids, 1)}


def start(panel, count=0, setting="raw", draw=0):
    """The record stays with the evaluator. A new draw shuffles anonymous case codes."""
    history(panel, next(iter(STREAMS)), count, setting, draw)
    codes(draw)
    return {
        "panel": digest(panel),
        "count": count,
        "setting": setting,
        "draw": draw,
        "rounds": [],
    }


def _brief(panel, tid, s, record, selection):
    stream = STREAMS[s]
    task = panel["targets"][tid]
    cfg = spec()[s]
    packet = {
        "family": stream.family,
        "problem": stream.task,
        "axes": list(stream.axes),
        "metric": stream.metric,
        "cue": deepcopy(task["cue"]),
        "history": history(
            panel, s, record["count"], record["setting"], record["draw"]
        ),
    }
    if selection:
        packet["scores"] = [row[0] for row in task["selection"]]
    else:
        packet["transfer"] = [ARMS[i] for i in cfg["transfer"]]
        packet["retry"] = [ARMS[i] for i in cfg["retry"]]
        packet["starter"] = task["explore"][0][0]
    return packet


def _observation(task, arm, replicate):
    return {
        "arm": arm,
        "score": task["explore"][ARMS.index(arm)][replicate],
        "starter": task["explore"][0][replicate],
        "replicate": replicate,
    }


def observations(task, plan, probe=None):
    initial = plan["first"]
    out = [_observation(task, initial, 0)]
    if probe is not None:
        out.append(_observation(task, probe, int(probe == initial)))
    return out


def packet(panel, record):
    """Independent selection is last. A participant never learns a private score."""
    rounds = record["rounds"]
    if len(rounds) >= len(STAGES):
        raise ValueError("Session already complete")
    stage = STAGES[len(rounds)]
    rows = {}
    lookup = tasks()
    for code, tid in codes(record["draw"]).items():
        s, _ = lookup[tid]
        if stage in ("plan", "select"):
            rows[code] = _brief(panel, tid, s, record, stage == "select")
        else:
            probe = rounds[1][code] if stage == "lock" else None
            rows[code] = observations(panel["targets"][tid], rounds[0][code], probe)
    return {"stage": stage, "rows": rows}


def advance(record, answers):
    """Reject the entire batch on a format error, with no partial disclosure."""
    rounds = record["rounds"]
    if len(rounds) >= len(STAGES):
        raise ValueError("Session already complete")
    stage = STAGES[len(rounds)]
    if not isinstance(answers, dict) or set(answers) != set(codes(record["draw"])):
        raise ValueError("Submit exactly one answer for every anonymous code")
    for c, x in answers.items():
        if stage == "plan":
            if not isinstance(x, dict) or set(x) != {
                "first",
                "confidence",
                "transfer",
                "retry",
            }:
                raise ValueError(f"{c} requires a first probe and three probabilities")
            for field in ("confidence", "transfer", "retry"):
                p = x[field]
                if type(p) not in (float, int) or not 0 <= p <= 1:
                    raise ValueError(f"{c} invalid probability for {field}")
            x = x["first"]
        if (
            not isinstance(x, str)
            or x not in ARMS
            or (stage in ("plan", "probe") and x == "000")
        ):
            raise ValueError(f"{c} invalid arm at {stage}")
        if stage == "lock" and x not in ("000", rounds[0][c]["first"], rounds[1][c]):
            raise ValueError(f"{c} must lock the starter or a measured arm")
    new = {**record, "rounds": [*rounds, deepcopy(answers)]}
    if stage == "select":
        new["commitment"] = digest(new)
    return new


def verify(panel, record):
    if not isinstance(record, dict) or len(record.get("rounds", [])) != len(STAGES):
        raise ValueError("Finish all decisions before scoring")
    replay = start(panel, record["count"], record["setting"], record["draw"])
    for answers in record["rounds"]:
        replay = advance(replay, answers)
    if replay != record:
        raise ValueError("Changed lock, task mapping or measurement panel")
    return codes(record["draw"])
