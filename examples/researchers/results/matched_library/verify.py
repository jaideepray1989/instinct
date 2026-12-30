"""Verify the four public arms and the paired, shared-decision invariant."""

import argparse
import csv
import re
from itertools import product
from pathlib import Path
from statistics import mean

from ..authored_ranked.verify import check, table

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT.parent / "expanded_ranked"
ARMS = "NXUK"
EPS = 1e-12
GAPS = {
    "K_vs_U": ("K", "U"),
    "K_vs_N": ("K", "N"),
    "K_vs_X": ("K", "X"),
    "U_vs_N": ("U", "N"),
    "X_vs_N": ("X", "N"),
}
CHANGES = ("block", "screen", "review", "sixth", "final", "score")


def is_digest(value):
    return bool(re.fullmatch("[a-f0-9]{64}", value))


def seeds(row, one, two):
    values = float(row[one]), float(row[two])
    check(all(0 <= v <= 1 for v in values), "Bad NDCG value")
    return values


def audit_run(r, h, programs):
    arm = r["arm"]
    check(
        all(is_digest(r[k]) for k in ("sixth", "final", "incumbent", "commitment")),
        "Invalid program or commitment",
    )
    option = int(r["edit"])
    data = [(r["incumbent"], seeds(r, "inc_1", "inc_2"))]
    data.extend((row["program"], seeds(row, "seed_a", "seed_b")) for row in h[:5])
    if r["error"]:
        check(
            r["error"].startswith("TimeoutError:")
            and not r["seed_1"]
            and not r["seed_2"],
            "Unexpected failure",
        )
    else:
        data.append((r["sixth"], seeds(r, "seed_1", "seed_2")))
    check(
        0 <= option < len(data)
        and data[option] == (r["final"], seeds(r, "score_1", "score_2")),
        "Changed finalist or seeds",
    )
    check(
        mean(data[option][1]) == max(mean(z[1]) for z in data), "Winner lost validation"
    )
    for source, values in data:
        check(
            programs.setdefault(source, values) == values,
            "Program measurements changed",
        )
    if arm in "NX":
        check(
            r["sixth"] == h[5]["program"] and r["cached"] == "1",
            "Historical sixth changed",
        )
        check(seeds(h[5], "seed_a", "seed_b") == data[6][1], "Changed historical seeds")
        prior = [i for i, v in enumerate(h, 1) if v["selected"] == "1"]
        check((prior or [0]) == [option], "Historical winner changed")
    return mean(data[option][1])


def paired(root):
    historical = table("experiments", "task draw arm edit", ARCHIVE)
    tasks = sorted({t for t, _, _, _ in historical})
    check(
        len(tasks) == 14
        and all(
            sum(t.split(".")[1] == fam for t in tasks) == 7 for fam in ("dnn", "gr")
        ),
        "Wrong cohort",
    )
    choices = table("choices", "task draw arm", root)
    runs = table("runs", "task draw arm", root)
    expected = set(product(tasks, "123", ARMS))
    check(
        set(runs) == expected and set(choices) == set(product(tasks, "123", "UK")),
        "Incomplete or extra rows",
    )
    output = []
    for t in tasks:
        programs = {}
        cache = {historical[t, d, a, "6"]["program"] for d, a in product("123", "NX")}
        for d in "123":
            arms = {a: runs[t, d, a] for a in ARMS}
            designs = {a: choices[t, d, a] for a in "UK"}
            check(
                len({v["incumbent"] for v in arms.values()}) == 1,
                "Different starting points",
            )
            z = {"task": t, "family": t.split(".")[1], "draw": d}
            for a, record in arms.items():
                h = [historical[t, d, "X" if a == "X" else "N", i] for i in "123456"]
                if a == "X":
                    check(
                        all(
                            h[i]["program"]
                            == historical[t, d, "N", str(i + 1)]["program"]
                            for i in range(5)
                        ),
                        "Different earlier edits",
                    )
                z[a] = audit_run(record, h, programs)
                if a in "UK":
                    q = designs[a]
                    check(
                        record["cached"] == str(int(record["sixth"] in cache)),
                        "Inconsistent reuse",
                    )
                    check(
                        q["winner"] in ("backup", "direct", "residual")
                        and q[q["winner"]] == record["sixth"],
                        "Vote changed",
                    )
                    check(
                        all(
                            is_digest(q[k])
                            for k in (
                                "backup",
                                "direct",
                                "residual",
                                "screen",
                                "review",
                            )
                            if q[k]
                        ),
                        "Invalid menu digest",
                    )
                    check(
                        bool(q["screen"]) == bool(q["block"])
                        and bool(q["review"]) == bool(q["direct"] or q["residual"]),
                        "Screen or review missing",
                    )
                    check(
                        not q["block"] or re.fullmatch("B[a-f0-9]{10}", q["block"]),
                        "Invalid block",
                    )
                    if a == "U":
                        check(
                            not q["anchor"] and not q["evidence"],
                            "Control received literature",
                        )
                    elif q["block"]:
                        check(q["anchor"] in q["evidence"].split(), "Source missing")
            u, k = designs["U"], designs["K"]
            check(u["backup"] == k["backup"], "Different backup")
            if u["block"] == k["block"]:
                check(
                    all(
                        u[v] == k[v]
                        for v in ("screen", "name", "direct", "residual", "review")
                    ),
                    "Different menus for same choice",
                )
            if u["review"] == k["review"]:
                check(
                    u["winner"] == k["winner"]
                    and arms["K"]["sixth"] == arms["U"]["sixth"],
                    "Identical menus got different votes",
                )
            if arms["K"]["sixth"] == arms["U"]["sixth"]:
                check(
                    arms["K"]["final"] == arms["U"]["final"],
                    "Same sixth changed finalist",
                )
            for key, a_b in GAPS.items():
                a, b = a_b
                z[key] = z[a] - z[b]
            for col in CHANGES:
                rows = arms if col in ("sixth", "final") else designs
                z["changed_" + col] = int(
                    abs(z["K_vs_U"]) > EPS
                    if col == "score"
                    else rows["K"][col] != rows["U"][col]
                )
            output.append(z)
    return output


def metrics(data, summary, identity):
    result = {**identity, **{k: mean(r[k] for r in data) for k in [*ARMS, *GAPS]}}
    for gap in GAPS:
        w = sum(r[gap] > EPS for r in data)
        l = sum(r[gap] < -EPS for r in data)
        result[gap + "_wtl"] = f"{w}/{len(data) - w - l}/{l}"
    for col in CHANGES:
        k = "changed_" + col
        result[k] = sum(r[k] for r in summary)
    return result


def calculate(root=ROOT):
    pairs = paired(root)
    by_task = []
    for t in sorted({p["task"] for p in pairs}):
        members = [p for p in pairs if p["task"] == t]
        by_task.append(
            metrics(members, members, {"task": t, "family": members[0]["family"]})
        )
    groups = [metrics(by_task, pairs, {"group": "all"})]
    for f in ("dnn", "gr"):
        groups.append(
            metrics(
                [p for p in by_task if p["family"] == f],
                [p for p in pairs if p["family"] == f],
                {"group": f},
            )
        )
    for d in "123":
        rows = [p for p in pairs if p["draw"] == d]
        groups.append(metrics(rows, rows, {"group": "draw" + d}))
    omit = []
    for t in by_task:
        others = [r for r in by_task if t != r]
        omit.append(
            {"omitted": t["task"], **{g: mean(p[g] for p in others) for g in GAPS}}
        )
    return {"pairs": pairs, "tasks": by_task, "groups": groups, "omit": omit}


def advance(results):
    return (
        all(
            v[key] > EPS
            for v in results["groups"][:3]
            for key in ("K_vs_U", "K_vs_N", "K_vs_X")
        )
        and sum(abs(v["K_vs_U"]) > EPS for v in results["tasks"]) >= 9
        and all(v["K_vs_U"] > EPS for v in results["omit"])
    )


def write(root=ROOT):
    for name, rows in calculate(root).items():
        with (root / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


def verify(root=ROOT):
    results = calculate(root)
    for name, rows in results.items():
        with (root / (name + ".csv")).open(encoding="utf-8", newline="") as f:
            data = list(csv.reader(f))
        check(
            data == [list(rows[0]), *[list(map(str, row.values())) for row in rows]],
            "Changed " + name,
        )
    return results["groups"][0]["K_vs_U"], advance(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    if parser.parse_args().write:
        write()
    print(verify())
