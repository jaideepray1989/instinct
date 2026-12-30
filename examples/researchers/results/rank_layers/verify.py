"""Recompute public candidate quality and vote outcomes without executing models."""

import csv
from collections import defaultdict
from itertools import product
from math import isclose
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ARMS = "NXL"
LABELS = ("backup", "direct", "residual")
TASKS = [
    "discovery." + family + "." + name
    for family, names in {
        "dnn": "catalog-center compatibility distinctiveness scarcity specialist substitutes veto",
        "gr": "comeback coupled-signals follow-through intent-blend organic-click price-fit return-window",
    }.items()
    for name in names.split()
]


def require(ok, why):
    if not ok:
        raise ValueError(why)


def load(name):
    with (HERE / (name + ".csv")).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream, strict=True))


def digests(rows):
    seen = {}
    for row in rows:
        key = row["task"], row["program"]
        require(len(key[1]) == 64 and len(row["lock"]) == 64, "Invalid receipt")
        fit = (row["fit1"], row["fit2"], row["error"])
        require(seen.setdefault(key, fit) == fit, "Conflicting validation fits")
    return seen


def validate(rows):
    menus = defaultdict(dict)
    prefixes = {}
    backups = {}
    digests(rows)
    for row in rows:
        t, d, a, k = row["task"], int(row["draw"]), row["arm"], row["option"]
        key = (t, d)
        prefix = (row["prefix"], row["prior"])
        require(
            len(prefix[0]) == 64 and prefixes.setdefault(key, prefix) == prefix,
            "Changed common edits",
        )
        if k == "backup":
            require(
                backups.setdefault(key, row["program"]) == row["program"],
                "Changed backup",
            )
        menu = menus[t, d, a]
        require(k in LABELS and k not in menu, "Invalid or duplicate option")
        require(row["voted"] in ("0", "1"), "Invalid vote")
        prior = float(row["prior"])
        ix = int(row["selected"])
        require(0 <= prior <= 1 and 0 <= ix <= 6, "Invalid path")
        kept = float(row["retained"])
        if row["error"]:
            require(
                not row["fit1"] and not row["fit2"] and ix != 6 and prior == kept,
                "Invalid failed fit",
            )
        else:
            scores = [float(row[f]) for f in ("fit1", "fit2")]
            require(all(0 <= v <= 1 for v in scores), "Invalid NDCG")
            score = mean(scores)
            require(
                isclose(kept, max(prior, score), abs_tol=1e-15, rel_tol=0),
                "Invalid retained score",
            )
            require(kept == (score if ix == 6 else prior), "Invalid validation winner")
        menu[k] = row
    require(set(menus) == set(product(TASKS, (1, 2, 3), ARMS)), "Missing menu")
    for menu in menus.values():
        require(
            "backup" in menu and sum(int(r["voted"]) for r in menu.values()) == 1,
            "Incomplete choice",
        )
        require(
            len({r["program"] for r in menu.values()}) == len(menu),
            "Duplicate candidate",
        )
    return menus


def histories(menus):
    rows = []
    for (t, d, a), m in sorted(menus.items()):
        vote = next(k for k, v in m.items() if v["voted"] == "1")
        selected = m[vote]
        result = {
            "task": t,
            "family": t.split(".")[1],
            "draw": d,
            "arm": a,
            "choice": vote,
            "selected": int(selected["selected"]),
            "prior": float(selected["prior"]),
            "vote": float(selected["retained"]),
            "size": len(m),
        }
        for k in LABELS:
            o = m.get(k, m["backup"])
            result[k] = float(o["retained"])
            result[k + "_raw"] = (
                "" if o["error"] else mean(float(o[f]) for f in ("fit1", "fit2"))
            )
        values = [float(r["retained"]) for r in m.values()]
        result["uniform"] = mean(values)
        result["ceiling"] = max(values)
        result["regret"] = max(values) - result["vote"]
        result["fixed"] = mean([result["direct"], result["residual"]])
        rows.append(result)
    return rows


def avg(rows, key):
    values = [r[key] for r in rows if r[key] != ""]
    return mean(values) if values else ""


def summarize(rows):
    result = []
    for group, a in product(("all", "dnn", "gr"), ARMS):
        part = [r for r in rows if r["arm"] == a and group in ("all", r["family"])]
        result.append(
            {
                "group": group,
                "arm": a,
                "histories": len(part),
                "replaced": sum(r["choice"] != "backup" for r in part),
                "replacement_selected": sum(
                    r["choice"] != "backup" and r["selected"] == 6 for r in part
                ),
                **{
                    k: avg(part, k)
                    for k in (
                        "prior",
                        "backup",
                        "direct_raw",
                        "residual_raw",
                        "direct",
                        "residual",
                        "fixed",
                        "vote",
                        "uniform",
                        "ceiling",
                        "regret",
                    )
                },
            }
        )
    return result


def task_table(rows):
    out = []
    for t in TASKS:
        group = {(r["arm"], r["draw"]): r for r in rows if r["task"] == t}
        item = {"task": t, "family": t.split(".")[1]}
        for a in ARMS:
            item[a] = mean(group[a, d]["vote"] for d in (1, 2, 3))
        for a in "NX":
            for k in ("vote", "direct", "residual", "fixed", "uniform", "ceiling"):
                item[k + "_vs_" + a] = mean(
                    group["L", d][k] - group[a, d][k] for d in (1, 2, 3)
                )
        out.append(item)
    for item in out:
        for a in "NX":
            item["omit_vs_" + a] = mean(
                r["vote_vs_" + a] for r in out if r["task"] != item["task"]
            )
    return out


def compare(tasks):
    result = []
    for group, a in product(("all", "dnn", "gr"), "NX"):
        rows = [r for r in tasks if group in ("all", r["family"])]
        for measure in ("vote", "direct", "residual", "fixed", "uniform", "ceiling"):
            diffs = [r[measure + "_vs_" + a] for r in rows]
            omit = [mean(diffs[:i] + diffs[i + 1 :]) for i in range(len(diffs))]
            result.append(
                {
                    "group": group,
                    "control": a,
                    "measure": measure,
                    "difference": mean(diffs),
                    "wins": sum(d > 1e-12 for d in diffs),
                    "ties": sum(abs(d) <= 1e-12 for d in diffs),
                    "losses": sum(d < -1e-12 for d in diffs),
                    "min_omit": min(omit),
                    "max_omit": max(omit),
                }
            )
    return result


def advance(comparisons):
    return (
        all(
            r["difference"] > 1e-12 and (r["group"] != "all" or r["min_omit"] > 1e-12)
            for r in comparisons
            if r["measure"] == "vote"
        )
        and next(
            r["difference"]
            for r in comparisons
            if r["group"] == "all" and r["control"] == "X" and r["measure"] == "fixed"
        )
        > 1e-12
    )


def tables(options):
    # Accept both freshly extracted measurements and the equivalent CSV rows.
    rows = [{k: str(v) for k, v in row.items()} for row in options]
    records = histories(validate(rows))
    tasks = task_table(records)
    return {
        "histories": records,
        "summary": summarize(records),
        "tasks": tasks,
        "comparisons": compare(tasks),
    }


def verify():
    outputs = tables(load("options"))
    for name, rows in outputs.items():
        require(
            load(name) == [{k: str(v) for k, v in r.items()} for r in rows],
            f"Changed {name}",
        )
    return outputs


if __name__ == "__main__":
    report = verify()
    for row in report["summary"]:
        print(row["group"], row["arm"], f"{row['vote']:.8f}")
    print("Meets development criteria", advance(report["comparisons"]))
