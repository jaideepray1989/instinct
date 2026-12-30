"""Independently verify the single comparison with the Python standard library."""

import csv
from collections import defaultdict
from itertools import product
from math import isclose
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent


def read(file):
    with (HERE / f"{file}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, strict=True))


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def match(x, y):
    require(
        isclose(float(x), float(y), rel_tol=1e-12, abs_tol=1e-12),
        f"Mismatch between {x} and {y}",
    )


def exact(deltas):
    """Enumerate every assignment of signs to the nonzero absolute ranks."""
    ds = [d for d in deltas if d]
    ranks = [
        1 + 2 * sum(abs(k) < abs(d) for k in ds) + sum(abs(k) == abs(d) for k in ds)
        for d in ds
    ]
    target = abs(sum(r if d > 0 else -r for d, r in zip(ds, ranks, strict=True)))
    extreme = sum(
        abs(sum(r * s for r, s in zip(ranks, signs, strict=True))) >= target
        for signs in product((-1, 1), repeat=len(ds))
    )
    return extreme / (2 ** len(ds))


def panel(row):
    """Reconstruct the NDCG headroom fraction from three paired refits."""
    require(row["metric"] == "ndcg@10", "Unexpected metric")
    a, b = (
        [float(row[f"{k}_{i}"]) for i in range(1, 4)] for k in ("incumbent", "final")
    )
    require(all(0 <= v <= 1 for v in a + b), "Invalid NDCG")
    ds = [y - x for x, y in zip(a, b, strict=True)]
    delta = mean(ds)
    normalized = delta / max(1 - mean(a), 1 - mean(b), 1.0e-9)
    match(delta, row["delta"])
    match(normalized, row["headroom"])
    return (
        normalized,
        min(ds) <= -0.10 + 1e-12,
        delta >= 0.005 - 1e-12 and sum(v > 0 for v in ds) >= 2,
    )


def check_scores(pairs):
    keys = {(t, d, a) for t, d in pairs for a in "NA"}
    panels = defaultdict(dict)
    groups = {}
    baselines = {}
    todo = {(t, d, j) for t, d in pairs for j in "123"}
    for v in read("panels"):
        t, d, a, j, p = (v[k] for k in ("task", "draw", "arm", "repeat", "panel"))
        require(
            (t, d, a) in keys
            and (t, d, j) in todo
            and p in ("1", "2")
            and p not in panels[t, d, a, j],
            "Unexpected panel",
        )
        require(groups.setdefault((d, j, p), v["pack"]) == v["pack"], "Unmatched panel")
        inc = tuple(v[f"incumbent_{i}"] for i in range(1, 4))
        require(baselines.setdefault((t, d, j, p), inc) == inc, "Unmatched incumbent")
        panels[t, d, a, j][p] = panel(v)
    require(
        len(set(groups.values())) == len(groups) == 18, "Expected 18 distinct panels"
    )
    scores = defaultdict(list)
    for v in read("receipts"):
        t, d, j = v["task"], v["draw"], v["repeat"]
        require((t, d, j) in todo, "Duplicate or unknown receipt")
        todo.remove((t, d, j))
        for a in "NA":
            group = panels[t, d, a, j]
            require(len(group) == 2, "Both panels required")
            severe = any(x[1] for x in group.values())
            points = -100 if severe else 100 * min(x[0] for x in group.values())
            match(v[a], points)
            confirmed = (
                not severe
                and float(pairs[t, d][a + "_validation"]) >= 0.005 - 1e-12
                and all(x[2] for x in group.values())
            )
            require(int(v[a + "_confirmed"]) == confirmed, "Inconsistent confirmation")
            scores[t, d, a].append(points)
        match(v["gain"], float(v["A"]) - float(v["N"]))
    require(not todo, "Missing receipts")
    hist = defaultdict(dict)
    for x in read("experiments"):
        key = (x["task"], x["draw"], x["arm"])
        j = int(x["edit"])
        require(j not in hist[key], "Duplicate edit")
        hist[key][j] = x
        match(x["score"], mean([float(x["seed_a"]), float(x["seed_b"])]))
    require(set(hist) == keys, "Incomplete histories")
    for t, d, a in sorted(keys):
        v = pairs[t, d]
        match(v[a], mean(scores[t, d, a]))
        series = hist[t, d, a]
        require(set(series) == set(range(1, 7)), "Invalid trial budget")
        require(
            series[1]["program"] == hist[t, d, "N"][1]["program"], "Unmatched opening"
        )
        selected = int(v[a + "_edit"])
        require(
            [j for j, x in series.items() if int(x["selected"])]
            == ([selected] if selected else []),
            "Incorrect finalist",
        )
        if selected:
            require(v[a + "_final"] == series[selected]["program"], "Program mismatch")
        base = mean(float(v["incumbent_" + k]) for k in "ab")
        val = float(series[selected]["score"]) if selected else base
        match(val - base, v[a + "_validation"])
        best = max(base, *[float(x["score"]) for x in series.values()])
        pick = int(v[a + "_best"])
        match(best, base if not pick else series[pick]["score"])
        if a == "N":
            match(best, val)
            continue
        floors = {
            j: min(float(x["seed_" + k]) - float(v["incumbent_" + k]) for k in "ab")
            for j, x in series.items()
        }
        positive = [
            j
            for j, f in floors.items()
            if f > 0 and f >= max(floors.values()) - 0.005 - 1e-12
        ]

        def order(j, series=series, floors=floors):
            row = series[j]
            return (
                ("tight", "balanced", "flexible").index(row["regime"] or "flexible"),
                int(row["size"]),
                -floors[j],
                j,
            )

        require(
            selected == (min(positive, key=order) if positive else 0),
            "Selection rule mismatch",
        )


def verify():
    ds = read("paired")
    pairs = {(v["task"], v["draw"]): v for v in ds}
    tasks = sorted({t for t, d in pairs})
    require(
        len(pairs) == len(ds) == 42
        and len(tasks) == 14
        and set(pairs) == set(product(tasks, "123")),
        "Unmatched sample",
    )
    check_scores(pairs)
    keys = ["N", "A", "gain"]
    values = {}
    for t in tasks:
        by_draw = [pairs[t, d] for d in "123"]
        for v in by_draw:
            match(float(v["A"]) - float(v["N"]), v["gain"])
        values[t] = {k: mean(float(v[k]) for v in by_draw) for k in keys}
    printed = read("tasks")
    require(
        len(printed) == 14 and {v["task"] for v in printed} == set(tasks),
        "Missing task",
    )
    for v in printed:
        for k in keys:
            match(v[k], values[v["task"]][k])
    groups = read("families")
    require(
        len(groups) == 3 and {v["group"] for v in groups} == {"all", "gr", "dnn"},
        "Family coverage",
    )
    (primary,) = read("primary")
    for v in [*groups, primary]:
        g = v["group"]
        xs = [k for t, k in values.items() if g in ("all", t.split(".")[1])]
        require(len(xs) == int(v["tasks"]) == (14 if g == "all" else 7), "Task count")
        for k in keys:
            match(v[k], mean(x[k] for x in xs))
        diffs = [x["gain"] for x in xs]
        match(v["median"], median(diffs))
        require(
            [sum(d > 0 for d in diffs), diffs.count(0), sum(d < 0 for d in diffs)]
            == [int(v[k]) for k in ("wins", "ties", "losses")],
            "Incorrect counts",
        )
        if v is not primary:
            print(
                f"{g:4} Max {float(v['N']):.3f}   Early {float(v['A']):.3f}   Change {float(v['gain']):+.3f}   {v['wins']}/{v['ties']}/{v['losses']}"
            )
    p = exact([v["gain"] for v in values.values()])
    match(p, primary["p"])
    (old,) = read("initial")
    prev = float(old["p"])
    adjusted = min(1, 2 * p) if p <= prev else min(1, max(p, 2 * prev))
    match(adjusted, primary["holm"])
    match(min(8 * p, 1), primary["bonferroni_eight"])
    print(f"Exact two-sided p = {p:.6g}. Holm-adjusted p = {adjusted:.6g}.")
    print("Verified 504 edits, 84 finalists and 504 panel receipts.")


if __name__ == "__main__":
    verify()
