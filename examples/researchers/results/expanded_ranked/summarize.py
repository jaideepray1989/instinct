"""Recompute paired scores and inspect equality of the recorded source programs."""

import csv
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ARMS = "NMREXC"
PAIRS = ("XN", "XM", "XR", "XE", "EM", "CX")


def rows(name):
    with (HERE / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, strict=True))


def require(valid, detail):
    if not valid:
        raise ValueError(detail)


def verify():
    raw = rows("paired")
    table = {(r["task"], r["draw"]): r for r in raw}
    ids = {t for t, d in table}
    require(len(table) == len(raw) == 42 and len(ids) == 14, "Invalid matched panel")
    require(set(table) == {(t, d) for t in ids for d in "123"}, "Missing draw")
    seen = defaultdict(dict)
    selected = {}
    for r in rows("experiments"):
        key = (r["task"], r["draw"], r["arm"])
        j = int(r["edit"])
        require(j not in seen[key], "Duplicate edit")
        seen[key][j] = r["program"]
        require(
            isclose(
                mean(float(r[k]) for k in ("seed_a", "seed_b")),
                float(r["score"]),
                abs_tol=1e-12,
            ),
            "Validation mean disagrees",
        )
        if int(r["selected"]):
            require(key not in selected, "Duplicate finalist")
            selected[key] = j
    targets = {(t, d, a) for t, d in table for a in ARMS}
    require(set(seen) == targets, "Wrong experiment panel")
    for r in rows("decisions"):
        key = t, d, a = (r["task"], r["draw"], r["arm"])
        targets.remove(key)
        data = table[t, d]
        require(set(seen[key]) == set(range(1, 7)), "Incomplete budget")
        require(
            all(seen[key][j] == seen[t, d, "N"][j] for j in range(1, 6)),
            "First five edits differ",
        )
        require(
            int(r["selected"]) == selected.get(key, 0) and r["points"] == data[a],
            "Inconsistent decision",
        )
        require(seen[key][6] == data[a + "_sixth"], "Incorrect sixth program")
        if key in selected:
            require(
                seen[key][selected[key]] == data[a + "_final"],
                "Incorrect finalist program",
            )
        require(
            set(r["retained"].split()) <= set(r["recalled"].split())
            and len(r["recalled"].split()) <= 4,
            "Broken citation scope",
        )
    require(not targets, "Missing decisions")
    tasks = {r["task"]: r for r in rows("tasks")}
    require(set(tasks) == ids and len(tasks) == 14, "Incorrect tasks")
    for t, r in tasks.items():
        require(
            r["family"] == t.split(".")[1] and r["family"] in ("dnn", "gr"),
            "Incorrect family",
        )
        for a in ARMS:
            actual = mean(float(table[t, d][a]) for d in "123")
            require(isclose(actual, float(r[a]), abs_tol=1e-12), "Incorrect task mean")
    groups = {r["group"]: r for r in rows("families")}
    require(set(groups) == {"all", "gr", "dnn"}, "Incorrect group")
    for group, r in groups.items():
        ts = [t for t in sorted(ids) if group == "all" or group == tasks[t]["family"]]
        require(
            len(ts) == int(r["tasks"]) == (14 if group == "all" else 7),
            "Incorrect family size",
        )
        for a in ARMS:
            require(
                isclose(
                    float(r[a]), mean(float(tasks[t][a]) for t in ts), abs_tol=1e-12
                ),
                "Incorrect group mean",
            )
        print(group.upper(), *(f"{a} {float(r[a]):.3f}" for a in ARMS))
        tests = [v for v in rows("tests") if v["group"] == group]
        require(len(tests) == len(PAIRS), "Missing contrast")
        for a, b in PAIRS:
            field = a + "_minus_" + b
            (test,) = [v for v in tests if v["contrast"] == field]
            diffs = []
            for t in ts:
                delta = mean(
                    float(table[t, d][a]) - float(table[t, d][b]) for d in "123"
                )
                require(
                    isclose(delta, float(tasks[t][field]), abs_tol=1e-12),
                    "Incorrect task contrast",
                )
                diffs.append(delta)
            for source in [r[field], test["gain"]]:
                require(
                    isclose(mean(diffs), float(source), abs_tol=1e-12),
                    "Incorrect group contrast",
                )
            wtl = (sum(v > 0 for v in diffs), diffs.count(0), sum(v < 0 for v in diffs))
            require(
                wtl == tuple(int(test[k]) for k in ("wins", "ties", "losses")),
                "Incorrect outcome counts",
            )
            for attr, suffix in (("same_sixth", "_sixth"), ("same_finalist", "_final")):
                count = sum(
                    table[t, d][a + suffix] == table[t, d][b + suffix]
                    for t in ts
                    for d in "123"
                )
                require(
                    count == int(test[attr]), "Incorrect number of identical programs"
                )
            if group == "all":
                print(
                    f"  {a} − {b} {mean(diffs):+.3f}   W/T/L {'/'.join(map(str, wtl))}"
                )
    print(
        "Verified 1,512 edits, 252 decisions, 42 paired draws and all task and family means."
    )


if __name__ == "__main__":
    verify()
