"""Recompute development contrasts and diversity counts from public tables."""

import csv
from itertools import product
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent


def table(name, fields):
    with (ROOT / f"{name}.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    keyed = {tuple(row[k] for k in fields.split()): row for row in rows}
    if len(rows) != len(keyed):
        raise ValueError(f"Duplicate {name} row")
    return keyed


def check(ok, why):
    if not ok:
        raise ValueError(why)


def match(x, y):
    check(isclose(float(x), float(y), abs_tol=1e-12, rel_tol=0), "Numerical mismatch")


def verify():
    pairs = table("paired", "task draw")
    choices = table("decisions", "task draw arm")
    attempts = table("attempts", "task draw arm edit")
    tasks = table("tasks", "task")
    families = table("families", "group")
    draws = table("draws", "draw")
    flow = table("flow", "arm group")
    ids = sorted(t for (t,) in tasks)
    check(
        len(ids) == 14
        and all(
            sum(t.startswith("discovery." + s + ".") for t in ids) == 7
            for s in ("dnn", "gr")
        ),
        "Expected seven DNN and GR tasks each",
    )
    for rows, axes in [
        (pairs, (ids, "123")),
        (choices, (ids, "123", "NK")),
        (attempts, (ids, "123", "NK", "0123456")),
        (families, (("all", "dnn", "gr"),)),
        (draws, ("123",)),
        (flow, ("NK", ("all", "dnn", "gr"))),
    ]:
        check(set(rows) == set(product(*axes)), "Changed denominator")
    for (t, d), r in pairs.items():
        selected = {}
        for a in "NK":
            dec = choices[t, d, a]
            check(dec["family"] == r["family"] == t.split(".")[1], "Changed family")
            group = [attempts[t, d, a, j] for j in "0123456"]
            check(group[-1]["program"] == dec["program"], "Wrong sixth program")
            for j, item in enumerate(group):
                if j < 6:
                    base = attempts[t, d, "N", str(j)]
                    check(
                        all(
                            base[k] == item[k]
                            for k in (
                                "program",
                                "seed_1",
                                "seed_2",
                                "score",
                                "error",
                                "hypothesis",
                            )
                        ),
                        "The first five edits differ",
                    )
                if item["error"]:
                    check(
                        not item["score"] and item["error"].startswith("TimeoutError:"),
                        "Unexpected error",
                    )
                else:
                    match(
                        item["score"],
                        mean(float(item[k]) for k in ("seed_1", "seed_2")),
                    )
            (winner,) = [z for z in group if z["selected"] == "1"]
            match(
                winner["score"], max(float(z["score"]) for z in group if not z["error"])
            )
            check(
                winner["edit"] == r[a + "_edit"] == dec["selected_edit"]
                and r[a + "_final"] == winner["program"],
                "Validation choice mismatch",
            )
            match(r[a], winner["score"])
            match(r[a + "_delta"], float(r[a]) - float(r[a + "_previous"]))
            match(
                dec["before"],
                max(float(z["score"]) for z in group[:-1] if not z["error"]),
            )
            check(
                dec["choice"] == r[a + "_choice"]
                and dec["choice"] in ("direct", "residual", "mixture", "backup"),
                "Missing choice",
            )
            check(
                dec["choice"] != "mixture" or dec["screen"] == "admit",
                "Unreviewed combination",
            )
            check(
                int(dec["sixth_won"]) == int(winner["edit"] == "6"),
                "Wrong validation win",
            )
            if not group[-1]["error"]:
                delta = [float(dec[k]) for k in ("seed_1_gain", "seed_2_gain")]
                match(mean(delta), float(group[-1]["score"]) - float(dec["before"]))
                check((min(delta) > 0) == int(dec["both_up"]), "Wrong seed agreement")
            selected[a] = winner
        diff = [
            float(selected["K"][k]) - float(selected["N"][k])
            for k in ("seed_1", "seed_2")
        ]
        for j, v in enumerate(diff, 1):
            match(v, r[f"seed_{j}_delta"])
        match(mean(diff), r["gain"])
        check(
            int(r["changed"]) == (r["K_final"] != r["N_final"]),
            "Wrong model comparison",
        )
        check(
            int(r["changed"]) or diff == [0, 0],
            "Identical programs have different scores",
        )

    def summarize(r, rows):
        for k in ["K", "N", "gain", "N_previous", "K_previous", "N_delta", "K_delta"]:
            match(r[k], mean(float(z[k]) for z in rows))
        gains = [float(z["gain"]) for z in rows]
        check(
            [int(r[k]) for k in ("wins", "ties", "losses")]
            == [sum(v > 0 for v in gains), gains.count(0), sum(v < 0 for v in gains)],
            "Wrong win counts",
        )
        match(r["changed"], sum(int(z["changed"]) for z in rows))

    for t in ids:
        check(tasks[t,]["family"] == t.split(".")[1], "Changed task family")
        summarize(tasks[t,], [pairs[t, d] for d in "123"])
    for d in "123":
        summarize(draws[d,], [pairs[t, d] for t in ids])
    for (f,), v in families.items():
        summarize(v, [z for z in tasks.values() if f in ("all", z["family"])])
    for (a, f), row in flow.items():
        data = [
            r for r in choices.values() if r["arm"] == a and f in ("all", r["family"])
        ]
        offered = [r for r in data if r["mean_js"]]
        trained = [r for r in data if r["choice"] != "backup"]
        mixes = [r for r in trained if r["choice"] == "mixture"]
        for k, group in [
            ("runs", data),
            ("offered", offered),
            ("challengers", trained),
            ("mixture", mixes),
        ]:
            match(row[k], len(group))
        match(row["distinct"], len({r["program"] for r in trained}))
        match(row["distinct_offers"], len({r["mix_key"] for r in offered}))
        for k, group in [("", trained), ("mixture_", mixes)]:
            match(row[k + "won"], sum(int(r["sixth_won"]) for r in group))
            match(
                row["both_seeds" if k == "" else "mixture_both"],
                sum(int(r["both_up"]) for r in group),
            )
        for k, col in [
            ("median_top1", "top1_disagreement"),
            ("median_js", "mean_js"),
            ("median_update", "relative_update"),
        ]:
            values = [float(z[col]) for z in offered]
            check(
                all(isfinite(x) and 0 <= x <= 1 for x in values),
                "Invalid diversity metric",
            )
            if values:
                match(row[k], median(values))
    return float(families["all",]["gain"])


if __name__ == "__main__":
    print(
        f"84 validation histories and 42 pairs verified. Memory minus control {verify():+.8f} NDCG@10."
    )
