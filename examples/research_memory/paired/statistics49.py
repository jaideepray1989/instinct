"""Exact paired inference. Tasks are the resampling unit throughout."""

from collections import Counter
from math import comb

import numpy as np


def mcnemar(w, l):
    """Two-sided exact binomial test conditioning on discordant pairs."""
    n = w + l
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(w, l) + 1)) / 2**n)


def sign_flip(values):
    """Enumerate all signs by DP for integer differences in successes."""
    vals = [abs(int(x)) for x in values if x]
    counts = {0: 1}
    for x in vals:
        updated = Counter()
        for v, n in counts.items():
            updated[v + x] += n
            updated[v - x] += n
        counts = updated
    target = abs(sum(values))
    return sum(n for v, n in counts.items() if abs(v) >= target) / 2 ** len(vals)


def holm(rows, field="p", out="p_holm"):
    ceiling = 0.0
    for i, r in enumerate(sorted(rows, key=lambda r: r[field])):
        ceiling = max(ceiling, min(1.0, (len(rows) - i) * r[field]))
        r[out] = ceiling


def bootstrap(values, draws):
    # A multinomial draw over unique task differences is the marginal paired bootstrap.
    vals, ct = np.unique(values, return_counts=True)
    n = len(values)
    resamples = np.random.default_rng(490321).multinomial(n, ct / n, size=50000)
    return tuple(
        float(v)
        for v in np.quantile((resamples @ vals) * 100 / (n * draws), [0.025, 0.975])
    )


def summarize(records, draws, pair):
    """Each record contains all four binary outcomes on one task and draw."""
    x, y = pair
    w = l = t = 0
    task = Counter()
    source = Counter()
    arch = Counter()
    for r in records:
        if str(r["draw"]) not in draws:
            continue
        delta = int(r[x]) - int(r[y])
        w += int(delta > 0)
        l += int(delta < 0)
        t += int(delta == 0)
        task[r["task"]] += delta
        source[r["source"]] += delta
        arch[r["family"]] += delta
    n = w + l + t
    assert n == len(task) * len(draws)
    diffs = list(task.values())
    lo, hi = bootstrap(diffs, len(draws))
    raw = sign_flip(diffs)
    if len(draws) == 1:
        assert raw == mcnemar(w, l)
    return {
        "draws": draws,
        "comparison": x + "-" + y,
        "tasks": len(task),
        "decisions": n,
        "wins": w,
        "ties": t,
        "losses": l,
        "tasks_up": sum(v > 0 for v in diffs),
        "tasks_tied": diffs.count(0),
        "tasks_down": sum(v < 0 for v in diffs),
        "delta_pp": (w - l) * 100 / n,
        "lo": lo,
        "hi": hi,
        "p": raw,
        "p_source": sign_flip(list(source.values())),
        "p_architecture": sign_flip(list(arch.values())),
    }
