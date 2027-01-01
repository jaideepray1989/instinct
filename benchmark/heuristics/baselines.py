"""Public-packet controls. No case IDs, response functions or evaluation scores."""

from math import dist, exp
from random import Random

from .catalog import ARMS, digest
from .protocol import advance, packet, start
from .scoring import sign

POLICIES = ("uniform", "association", "neighbors")


def _scale(xs):
    low = min(xs)
    spread = max(max(xs) - low, 1e-9)
    return [(x - low) / spread for x in xs]


def _flat(row):
    return [value for pair in row["cue"] for value in pair]


def prior(row):
    """A no-fit association baseline, optionally shrunk toward similar source outcomes."""
    cue = row["cue"]
    strength = _scale(
        [sum(cue[i][int(bit)] for i, bit in enumerate(arm)) for arm in ARMS]
    )
    if not row["history"]:
        return strength
    weights = []
    estimates = []
    for item in row["history"]:
        weights.append(1 / (dist(_flat(item), _flat(row)) ** 3 + 1e-5))
        estimates.append(_scale([sign(row["metric"]) * s for s in item["scores"]]))
    return [
        0.3 * base
        + 0.7 * sum(w * y for w, y in zip(weights, col, strict=True)) / sum(weights)
        for base, col in zip(strength, zip(*estimates, strict=True), strict=True)
    ]


def _answers(brief, revealed, policy, draw):
    """The selection path has no access to the exploration transcript."""
    rng = Random(digest([brief["cue"], draw, "strategy"]))
    if policy == "uniform":
        if "scores" in brief:
            return rng.choice(ARMS)
        if not revealed:
            return {
                "first": rng.choice(ARMS[1:]),
                "transfer": rng.choice([0.25, 0.75]),
                "retry": rng.choice([0.25, 0.75]),
                "confidence": 0.5,
            }
        if len(revealed) == 1:
            return rng.choice([a for a in ARMS[1:] if a != revealed[0]["arm"]])
    if "scores" in brief:
        measured = _scale([sign(brief["metric"]) * v for v in brief["scores"]])
        if brief["history"]:
            # A weak historical prior may override only a close leader.
            measured = [
                0.8 * x + 0.2 * y for x, y in zip(measured, prior(brief), strict=True)
            ]
        return ARMS[max(range(8), key=measured.__getitem__)]
    estimate = prior(brief)
    if not revealed:

        def probability(pair):
            a, b = map(ARMS.index, pair)
            return round(1 / (1 + exp(-3 * (estimate[b] - estimate[a]))), 6)

        top = max(range(1, 8), key=estimate.__getitem__)
        return {
            "first": ARMS[top],
            "transfer": probability(brief["transfer"]),
            "retry": probability(brief["retry"]),
            "confidence": probability(("000", ARMS[top])),
        }
    if len(revealed) == 1:
        others = [a for a in ARMS[1:] if a != revealed[0]["arm"]]
        return max(
            others, key=lambda a: estimate[ARMS.index(a)] + rng.uniform(-0.035, 0.035)
        )
    return max(
        ["000"] + [v["arm"] for v in revealed],
        key=lambda a: sum(
            sign(brief["metric"]) * (v["score"] - v["starter"])
            for v in revealed
            if v["arm"] == a
        ),
    )


def run(panel, policy="neighbors", count=8, setting="raw", draw=0):
    if policy not in POLICIES or (policy != "neighbors" and count):
        raise ValueError("Only neighbors uses history")
    record = start(panel, count, setting, draw)
    initial = packet(panel, record)["rows"]
    for stage in ("plan", "probe", "lock", "select"):
        rows = packet(panel, record)["rows"]
        answers = {
            code: _answers(
                row if stage == "select" else initial[code],
                row if stage in ("probe", "lock") else [],
                policy,
                draw,
            )
            for code, row in rows.items()
        }
        record = advance(record, answers)
    return record
