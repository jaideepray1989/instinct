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
    keys = {(t, d, a) for t, d in pairs for a in "NS"}
    panels = defaultdict(dict)
    packs = {}
    base = {}
    for r in read("panels"):
        t, d, a, j = r["task"], r["draw"], r["arm"], r["panel"]
        require(
            j in ("1", "2") and j not in panels[t, d, a], "Duplicated or unknown panel"
        )
        require(packs.setdefault((d, j), r["pack"]) == r["pack"], "Panel mismatch")
        inc = tuple(r[f"incumbent_{i}"] for i in range(1, 4))
        require(base.setdefault((t, d, j), inc) == inc, "Incumbent mismatch")
        panels[t, d, a][j] = panel(r)
    require(set(panels) == keys and len(set(packs.values())) == 6, "Missing panels")
    experiments = defaultdict(dict)
    for r in read("experiments"):
        k = (r["task"], r["draw"], r["arm"])
        j = int(r["edit"])
        require(j not in experiments[k], "Duplicate program slot")
        match(mean((float(r["seed_a"]), float(r["seed_b"]))), r["score"])
        experiments[k][j] = r
    require(set(experiments) == keys, "Missing experiment history")
    for decision in read("decisions"):
        k = t, d, a = decision["task"], decision["draw"], decision["arm"]
        require(k in keys, "Broken decision pairing")
        keys.remove(k)
        row = pairs[t, d]
        history = experiments[k]
        require(set(history) == set(range(1, 7)), "Invalid trial budget")
        for i in range(1, 6):
            other = experiments[t, d, "N"].get(i, {})
            for col in ("program", "seed_a", "seed_b", "hypothesis"):
                require(
                    history[i][col] == other.get(col), "Unmatched first five trials"
                )
        require(row[a + "_sixth"] == history[6]["program"], "Changed sixth program")
        selected = int(row[a + "_edit"])
        require(selected == int(decision["selected"]), "Selection mismatch")
        require(
            [j for j, r in history.items() if int(r["selected"])]
            == ([selected] if selected > 0 else []),
            "Wrong selection",
        )
        if selected > 0:
            require(row[a + "_final"] == history[selected]["program"], "Wrong finalist")
            match(
                max(float(v["score"]) for v in history.values()),
                history[selected]["score"],
            )
        refits = panels[k]
        require(len(refits) == 2, "Requires two independent panels")
        severe = any(v[1] for v in refits.values())
        confirmed = (
            not severe
            and float(decision["validation_delta"]) >= 0.005 - 1e-12
            and all(v[2] for v in refits.values())
        )
        require(
            severe == int(decision["severe"])
            and confirmed == int(decision["confirmed"]) == int(row[a + "_confirmed"]),
            "Confirmation mismatch",
        )
        points = -100.0 if severe else 100 * min(v[0] for v in refits.values())
        match(points, row[a])
        match(points, decision["points"])
        require(
            set(decision["retained"].split()) <= set(decision["recalled"].split())
            and len(decision["recalled"].split()) <= 4,
            "Citation scope",
        )
    require(not keys, "Missing decisions")


def verify():
    rows = read("paired")
    pairs = {(x["task"], x["draw"]): x for x in rows}
    tasks = sorted({r["task"] for r in rows})
    require(
        len(rows) == len(pairs) == 42
        and len(tasks) == 14
        and set(pairs) == set(product(tasks, "123")),
        "Missing match",
    )
    check_scores(pairs)
    values = {}
    for t in tasks:
        by_draw = [pairs[t, d] for d in "123"]
        for x in by_draw:
            require(x["family"] == t.split(".")[1], "Wrong family")
            delta = float(x["S"]) - float(x["N"])
            match(x["gain"], delta)
            if x["S_final"] == x["N_final"]:
                require(delta == 0, "Different scores for one finalist")
        values[t] = {k: mean(float(x[k]) for x in by_draw) for k in ("N", "S", "gain")}

    def check(row, observations):
        for k in ("N", "S", "gain"):
            match(row[k], mean(v[k] for v in observations))
        ds = [v["gain"] for v in observations]
        require(
            [int(row[k]) for k in ("wins", "ties", "losses")]
            == [sum(v > 0 for v in ds), ds.count(0), sum(v < 0 for v in ds)],
            "Outcome count",
        )

    totals = read("tasks")
    require(
        len(totals) == 14 and {r["task"] for r in totals} == set(tasks),
        "Missing aggregate",
    )
    for row in totals:
        check(
            row,
            [
                {k: float(pairs[row["task"], d][k]) for k in ("N", "S", "gain")}
                for d in "123"
            ],
        )
    groups = read("families")
    require(
        {r["group"] for r in groups} == {"all", "gr", "dnn"} and len(groups) == 3,
        "Group labels",
    )
    for row in groups:
        g = row["group"]
        group = [v for t, v in values.items() if g in ("all", t.split(".")[1])]
        require(
            len(group) == int(row["tasks"]) == (14 if g == "all" else 7), "Family size"
        )
        check(row, group)
        print(
            f"{g:4}  Max {float(row['N']):.3f}    Ranked {float(row['S']):.3f}    Difference {float(row['gain']):+.3f}    W/T/L {row['wins']}/{row['ties']}/{row['losses']}"
        )
    (result,) = read("primary")
    check(result, list(values.values()))
    ds = [v["gain"] for v in values.values()]
    match(median(ds), result["median"])
    p = exact(ds)
    match(result["p"], p)
    print(
        f"Exact two-sided signed-rank p = {p:.6g} over {sum(d != 0 for d in ds)} nonzero task differences"
    )
    print("Verified 504 edits, 84 decisions and 168 panel receipts.")


if __name__ == "__main__":
    verify()
