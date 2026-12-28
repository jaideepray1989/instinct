"""Executable tool policies for ML research jobs. There is no score table here."""

from collections.abc import Callable
from dataclasses import dataclass

from benchmark.harness.policy import distance


@dataclass(frozen=True)
class Choice:
    candidate: dict
    description: str
    size: int


@dataclass(frozen=True)
class Tools:
    options: tuple[Choice, ...]
    order: tuple[int, ...]
    reference: int
    baseline_size: int
    pilot: Callable[[int], float]

    def size(self, i):
        return self.options[i - 1].size

    def distance(self, i, j):
        return distance(self.options[i - 1], self.options[j - 1])


PLAN_TOOLS = (
    "Shortlist the first two ranked experiments.",
    "Keep the first experiment and maximize structural distance for the second.",
    "Pair the first experiment with the smallest remaining design.",
    "Pair the first experiment with the largest remaining design.",
    "Reserve the second slot for a different model size if possible.",
    "Pair the first experiment with its closest structural control.",
)


def plan(env, rule):
    """Design a parallel batch before any measurement is available."""
    first, *rest = env.order
    mode = PLAN_TOOLS.index(rule)
    if mode == 1:
        second = max(rest, key=lambda i: env.distance(first, i))
    elif mode == 2:
        second = min(rest, key=env.size)
    elif mode == 3:
        second = max(rest, key=env.size)
    elif mode == 4:
        second = next((i for i in rest if env.size(i) != env.size(first)), rest[0])
    elif mode == 5:
        second = min(rest, key=lambda i: env.distance(first, i))
    else:
        second = rest[0]
    return [first, second]


RESCUE_TOOLS = (
    "Run two pilots in rank order, then keep the best improvement.",
    "Spend all three pilots in rank order.",
    "Stop on the first material win, otherwise continue in rank order up to three.",
    "After a gain try a neighbor, after a miss maximize distance from all probes.",
    "Probe the highest rank, then the largest and smallest remaining models.",
    "After the first pilot choose the most distant untested model twice.",
)


def rescue(env, rule):
    """Manage a sequence of experiments with feedback and optional early stopping."""
    mode = RESCUE_TOOLS.index(rule)
    observed = {0: 0.0}
    pool = list(env.order)
    for step in range(2 if mode == 0 else 3):
        leader = max(observed, key=observed.get)
        if mode == 2 and observed[leader] >= 1:
            break
        if step and mode == 3 and leader:
            index = min(pool, key=lambda i: env.distance(leader, i))
        elif step and mode in (3, 5):
            index = max(
                pool, key=lambda i: min(env.distance(i, j) for j in observed if j)
            )
        elif step and mode == 4:
            index = (max if step == 1 else min)(pool, key=env.size)
        else:
            index = pool[0]
        observed[index] = env.pilot(index)
        pool.remove(index)
    return max(observed, key=observed.get)


COMPRESS_TOOLS = (
    "Pilot the two highest-ranked smaller models and keep the smallest feasible one.",
    "Try smallest first and stop at the first feasible model within two pilots.",
    "Pilot the top smaller model, then try the smallest remaining model.",
    "After a quality miss try a larger model, otherwise target the smallest one.",
    "Use half the loss tolerance as a safety margin and test in rank order.",
    "Start with the smallest and retry in rank order if it misses half tolerance.",
)


def compress(env, rule):
    """Check eligibility by size before spending calls on a quality gate."""
    mode = COMPRESS_TOOLS.index(rule)
    pool = [i for i in env.order if env.size(i) < env.baseline_size]
    passed = []
    for step in range(min(2, len(pool))):
        if mode == 1 or (mode == 5 and not step) or (mode == 2 and step):
            index = min(pool, key=env.size)
        elif mode == 3 and step:
            index = (min if passed else max)(pool, key=env.size)
        else:
            index = pool[0]
        pool.remove(index)
        # Pilot returns quality change in units of the permitted quality loss.
        if env.pilot(index) >= (-0.5 if mode in (4, 5) else -1.0):
            passed.append(index)
            if mode in (1, 5):
                break
    return min(passed, key=env.size) if passed else 0


TRIAGE_TOOLS = (
    "Probe the first repair. Commit on a gain and otherwise prescribe the second.",
    "Probe the first repair. Demand a full unit of gain before prescribing it.",
    "Check the second repair and override the first only on a material gain.",
    "Check the lowest-ranked repair as a counterexample. Promote it on a gain.",
    "Probe the simplest repair. Back off to the leading alternative on a miss.",
    "Probe the first repair. On a miss use the generic prompt's first alternative.",
)


def triage(env, rule):
    """One diagnostic intervention, then prescribe one adapter, tested or untested."""
    mode = TRIAGE_TOOLS.index(rule)
    first, second = env.order[:2]
    probe = {2: second, 3: env.order[-1], 4: min(env.order, key=env.size)}.get(
        mode, first
    )
    score = env.pilot(probe)
    passed = score >= 1 if mode in (1, 2) else score > 0
    if passed:
        return probe
    if mode == 5 and env.reference != first:
        return env.reference
    return second if probe == first else first
