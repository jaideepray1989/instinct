"""Audit the separate transfer cohort using the Python standard library."""

import csv
from collections import defaultdict
from itertools import product
from math import isclose
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent


def read(key):
    with (HERE / (key + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, strict=True))


def require(value):
    if not value:
        raise ValueError("Missing or inconsistent rows")


def match(x, y):
    require(isclose(float(x), float(y), abs_tol=1e-12, rel_tol=1e-12))


def exact(ds):
    nz = [x for x in ds if x]
    r = [1 + sum((abs(v) < abs(x)) * 2 + (abs(v) == abs(x)) for v in nz) for x in nz]

    def signed(signs):
        return abs(sum(q * z for q, z in zip(r, signs, strict=True)))

    threshold = signed([1 if x > 0 else -1 for x in nz])
    return sum(
        signed(v) >= threshold for v in product((-1, 1), repeat=len(r))
    ) / 2 ** len(r)


def verify():
    pairs = read("paired")
    tasks = {v["task"] for v in pairs}
    keys = set(product(tasks, "123"))
    require(
        len(tasks) == 14
        and len(pairs) == 42
        and {(v["task"], v["draw"]) for v in pairs} == keys
    )
    require(all(sum(t.split(".")[1] == k for t in tasks) == 7 for k in ("gr", "dnn")))
    panel_score = defaultdict(list)
    seen = set()
    inc = {}
    packs = {}
    for v in read("panels"):
        t, d, a, j = [v[k] for k in ("task", "draw", "arm", "panel")]
        require(
            (t, d) in keys
            and a in ("N", "E")
            and j in ("1", "2")
            and (t, d, a, j) not in seen
        )
        seen.add((t, d, a, j))
        require(packs.setdefault((d, j), v["pack"]) == v["pack"])
        x, y = (
            [float(v[f"{k}_{i}"]) for i in range(1, 4)] for k in ("incumbent", "final")
        )
        require(inc.setdefault((t, d, j), x) == x and all(0 <= z <= 1 for z in x + y))
        gains = [z - w for w, z in zip(x, y, strict=True)]
        delta = mean(gains) / max(1 - mean(x), 1 - mean(y), 1e-9)
        panel_score[t, d, a].append(
            -100 if min(gains) <= -0.10 + 1e-12 else 100 * delta
        )
    require(len(seen) == 168 and len(set(packs.values())) == 6)
    trials = {}
    for v in read("experiments"):
        key = v["task"], v["draw"], v["arm"], int(v["edit"])
        require(key not in trials)
        trials[key] = v
        if v["status"] == "timeout":
            require(
                v["edit"] in ("5", "6")
                and v["name"] == "recurrent"
                and v["selected"] == "0"
            )
            require(not any(v[k] for k in ("score", "seed_a", "seed_b")))
            continue
        require(v["status"] == "eligible")
        match(v["score"], mean([float(v["seed_a"]), float(v["seed_b"])]))
    require(sum(v["status"] == "timeout" for v in trials.values()) == 7)
    require(len(trials) == 504)
    values = defaultdict(list)
    for z in pairs:
        t, d = z["task"], z["draw"]
        for a in "NE":
            match(z[a], min(panel_score[t, d, a]))
            programs = [trials[t, d, a, j] for j in range(1, 7)]
            require(
                [int(v["edit"]) for v in programs if int(v["selected"])]
                == ([int(z[a + "_edit"])] if int(z[a + "_edit"]) else [])
            )
            for v in programs:
                i = int(v["edit"])
                if i <= 2:
                    require(v["program"] == trials[t, d, "N", i]["program"])
                if int(v["selected"]):
                    require(v["program"] == z[a + "_final"])
                    match(
                        v["score"],
                        max(
                            float(x["score"])
                            for x in programs
                            if x["status"] == "eligible"
                        ),
                    )
                if int(v["challenger"]):
                    require(i in (4, 6))
        match(z["gain"], float(z["E"]) - float(z["N"]))
        values[t].append(z)
    taskrows = read("tasks")
    require(len(taskrows) == 14 and {v["task"] for v in taskrows} == tasks)
    for v in taskrows:
        for k in ("N", "E", "gain"):
            match(v[k], mean(float(z[k]) for z in values[v["task"]]))
    groups = read("families")
    require(len(groups) == 3 and {v["group"] for v in groups} == {"dnn", "gr", "all"})
    for g in groups:
        rows = [v for v in taskrows if g["group"] in ("all", v["task"].split(".")[1])]
        for k in ("N", "E", "gain"):
            match(g[k], mean(float(z[k]) for z in rows))
        ds = [float(q["gain"]) for q in rows]
        match(g["median"], median(ds))
        require(
            [sum(x > 0 for x in ds), ds.count(0), sum(x < 0 for x in ds)]
            == [int(g[k]) for k in ("wins", "ties", "losses")]
        )
        print(g["group"], g["N"], g["E"], g["gain"])
    (p,) = read("primary")
    require(all(p[k] == x for g in groups if g["group"] == "all" for k, x in g.items()))
    prob = exact([float(v["gain"]) for v in taskrows])
    match(p["p"], prob)
    match(p["bonferroni_nine"], min(1, 9 * prob))
    print("Verified 504 experiments and 168 panels. Exact p =", prob)


if __name__ == "__main__":
    verify()
