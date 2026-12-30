"""Optional cross-task calibration of a sixth-edit vote on public histories.

For one previous decision a training example needs both seed differences
for every offered option. Collect these in independent development replays.
Never fill in the missing outcomes of a live session or count untried options
as losses. The review callback receives no scores for the final pair.
"""

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite, log, log1p, tanh
from statistics import mean

from ..variants import _valid_vote

MIN_TASKS = 4
RIDGE = 0.5
MIN_EDGE = 0.02


@dataclass(frozen=True)
class Example:
    """One complete, anonymous decision. The problem key is for exclusion only."""

    problem: str
    features: tuple[tuple[float, ...], ...]
    utility: tuple[float, ...]


def _problem(state):
    normalized = " ".join(state["problem"].casefold().split())
    if (
        state["through"] != 6
        or state["family"] not in ("dnn", "gr")
        or state["metric"] != "ndcg@10"
        or not normalized
        or not isfinite(state["minimum_gain"])
        or state["minimum_gain"] <= 0
    ):
        raise ValueError("Expected the public DNN or GR review after edit four")
    return sha256(normalized.encode()).hexdigest()


def _number(x):
    if isinstance(x, bool) or not isinstance(x, (float, int)) or not isfinite(x):
        raise ValueError("Expected a finite measurement")
    return x


def _inputs(packet, vote):
    if (
        packet["stage"] != "review"
        or len(packet["candidates"]) < 2
        or not _valid_vote(vote, packet["candidates"])
    ):
        raise ValueError("Expected a complete review")
    key = _problem(packet["state"])
    info = packet["behavior"]
    models = info["models"]
    pairs = {}
    for r in info["pairs"]:
        link = frozenset((r["left"], r["right"]))
        if len(link) != 2 or link in pairs:
            raise ValueError("Duplicate relationship")
        pairs[link] = tuple(
            _number(r[k]) for k in ("top1_disagreement", "mean_js", "relative_update")
        )
        if not all(0 <= x <= 1 for x in pairs[link]):
            raise ValueError("Invalid pair diagnostic")
    rows = []
    for i, label in enumerate(vote["order"]):
        # Relative scales avoid interpreting a 16-row slate's entropy as
        # if it came from a 64-item retrieval distribution.
        features = [float(i == 0), float(i == 0 and vote["clear"])]
        for k in ("elements", "entropy_nats", "rms_contrast", "rms_update"):
            x, y = (_number(models[n][k]) for n in (label, "Leader"))
            if min(x, y) < 0:
                raise ValueError("Invalid model diagnostic")
            features.append(tanh(log1p(x) - log1p(y)))
        for other in ("Leader", "Lead"):
            pair = pairs.get(frozenset((label, other)))
            if pair is None:
                raise ValueError("Missing comparison with a fixed model")
            disagree, js, response = pair
            features.extend((disagree, js / log(2), response))
        rows.append(tuple(features))
    return key, tuple(rows)


def example(packet, vote, gains):
    """Encode one completed historical menu, with outcomes relative to edit 0–5 best."""
    key, rows = _inputs(packet, vote)
    if not isinstance(gains, dict) or gains.keys() != packet["candidates"].keys():
        raise ValueError("Every offered option needs measured public outcomes")
    targets = []
    for name in vote["order"]:
        values = gains[name]
        if not isinstance(values, (list, tuple)) or len(values) != 2:
            raise ValueError("Expected two paired validation differences")
        a, b = map(_number, values)
        if max(abs(a), abs(b)) > 1:
            raise ValueError("NDCG difference outside [-1,1]")
        # Shrink a mean gain halfway toward the weaker validation seed.
        gain = (mean([a, b]) + min(a, b)) / 2
        targets.append(max(0.0, min(1.0, gain / packet["state"]["minimum_gain"])))
    return Example(key, rows, tuple(targets))


def rerank(packet, vote, history):
    """Keep the reviewer unless the same replacement wins every deletion check.

    Exclude all draws of the current problem before fitting. Callers should
    also exclude related tasks that use different wording for the same problem.
    Each arm supplies its own history, never that of a competing policy.
    """
    import numpy as np

    key, rows = _inputs(packet, vote)
    groups = defaultdict(list)
    for past in history:
        if past.problem != key:
            groups[past.problem].append(past)
    trace = {"action": "keep", "training_tasks": len(groups), "excluded": key}
    original = deepcopy(vote)
    if len(groups) < MIN_TASKS:
        return original, dict(trace, reason="Too few other problems")
    # Center within each decision. Learn relative preference, without an
    # intercept, task names, source strings, arm IDs or attachment labels.
    gram, rhs = [], []
    for task in sorted(groups):
        menus = groups[task]
        g = np.zeros((len(rows[0]), len(rows[0])))
        h = np.zeros(len(rows[0]))
        for menu in menus:
            x, y = np.array(menu.features), np.array(menu.utility)
            x = x - x.mean(axis=0)
            size = len(x) * len(menus)
            g += (x.T @ x) / size
            h += (x.T @ (y - y.mean())) / size
        gram.append(g)
        rhs.append(h)
    q = np.array(rows)
    q = q - q.mean(axis=0)
    matrix = np.sum(gram, axis=0) + RIDGE * np.eye(q.shape[1])
    target = np.sum(rhs, axis=0)
    scores = q @ np.linalg.solve(matrix, target)
    predictions = np.array(
        [scores]
        + [
            q @ np.linalg.solve(matrix - g, target - h)
            for g, h in zip(gram, rhs, strict=True)
        ]
    )
    if not np.isfinite(predictions).all():
        raise ValueError("Invalid preference predictions")
    winner = int(np.argmax(scores))
    rivals = np.delete(predictions, winner, axis=1)
    worst_gap = float(np.min(predictions[:, winner] - rivals.max(axis=1)))
    trace.update(
        scores=dict(zip(vote["order"], scores.tolist(), strict=True)),
        minimum_gap=worst_gap,
        original=vote["order"][0],
    )
    if winner == 0 or worst_gap < MIN_EDGE:
        return original, dict(trace, reason="No stable margin for an override")
    label = vote["order"][winner]
    original["order"].insert(0, original["order"].pop(winner))
    original["reasons"][label] = (
        "Public cross-task calibration promoted this option. The reviewer wrote, "
        + original["reasons"][label]
    )
    return original, dict(trace, action="replace", promoted=label)


def calibrated(decide, history, audit):
    """Wrap a catalogue decision callback. Only the final review can change."""
    records = tuple(history)

    def callback(packet):
        if packet["stage"] != "review":
            return decide(packet)
        vote = decide(deepcopy(packet))
        if "behavior" not in packet or not _valid_vote(vote, packet["candidates"]):
            return vote
        result, log = rerank(packet, vote, records)
        audit.append({"vote": deepcopy(vote), **log})
        return result

    return callback
