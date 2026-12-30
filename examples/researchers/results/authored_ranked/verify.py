"""Recompute development contrasts and authoring decisions from public tables."""

import csv
from itertools import product
from math import isclose
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def table(name, fields, root=ROOT):
    with (root / f"{name}.csv").open(newline="", encoding="utf-8") as f:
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
    return verify_tables(table, tie_tolerance=0)


def verify_tables(load, *, tie_tolerance):
    """Check a paired authoring study under its declared tie rule."""
    pairs = load("paired", "task draw")
    backup = load("backup", "task draw")
    choices = load("decisions", "task draw arm")
    attempts = load("attempts", "task draw arm edit")
    tasks = load("tasks", "task")
    families = load("families", "group")
    draws = load("draws", "draw")
    flow = load("flow", "arm group")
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
        (backup, (ids, "123")),
        (choices, (ids, "123", "NK")),
        (attempts, (ids, "123", "NK", "0123456")),
        (families, (("all", "dnn", "gr"),)),
        (draws, ("123",)),
        (flow, ("NK", ("all", "dnn", "gr"))),
    ]:
        check(set(rows) == set(product(*axes)), "Changed denominator")
    for (t, d), r in pairs.items():
        control = backup[t, d]
        match(control["base"], r["through5"])
        match(control["locked"], r["backup"])
        match(control["locked"], max(float(control["raw"]), float(control["base"])))
        match(
            control["base"], mean(float(control[k]) for k in ("seed_one", "seed_two"))
        )
        match(
            control["raw"],
            float(control["base"])
            + mean(float(control[k]) for k in ("delta_one", "delta_two")),
        )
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
                and dec["choice"] in ("direct", "residual", "backup"),
                "Missing choice",
            )
            check(
                int(dec["sixth_won"]) == int(winner["edit"] == "6"),
                "Wrong validation win",
            )
            if not group[-1]["error"]:
                delta = [float(dec[k]) for k in ("seed_1_gain", "seed_2_gain")]
                for k, g in zip(("seed_one", "seed_two"), delta, strict=True):
                    col = "seed_1" if k == "seed_one" else "seed_2"
                    match(g, float(group[-1][col]) - float(control[k]))
                match(mean(delta), float(group[-1]["score"]) - float(dec["before"]))
                check((min(delta) > 0) == int(dec["both_up"]), "Wrong seed agreement")
            else:
                check(
                    dec["both_up"] == "0"
                    and not dec["seed_1_gain"]
                    and not dec["seed_2_gain"],
                    "Timeout marked as a gain",
                )
            selected[a] = winner
            check(
                bool(dec["mechanism"])
                == bool(dec["link"])
                == bool(dec["source_url"])
                == (a == "K" and bool(dec["operator_sha"])),
                "Wrong evidence attribution",
            )
            if dec["choice"] != "backup":
                check(
                    dec["approved"] == "1"
                    and dec["voted"] == "1"
                    and any(
                        key.endswith("." + dec["choice"])
                        for key in dec["admitted"].split("|")
                    ),
                    "Unapproved or unranked challenger",
                )
            else:
                match(r[a], r["backup"])
                check(dec["program"] == control["program"], "Wrong independent backup")
                match(group[-1]["score"], control["raw"])
                match(dec["seed_1_gain"], control["delta_one"])
                match(dec["seed_2_gain"], control["delta_two"])
            match(dec["beats_backup"], int(float(r[a]) > float(r["backup"])))
            match(dec["sixth_won"], int(winner == group[-1]))
            match(r["through5"], dec["before"])
        match(r["vs_backup"], float(r["K"]) - float(r["backup"]))
        match(r["vs_previous_N"], float(r["K"]) - float(r["N_previous"]))
        diff = [
            float(selected["K"][k]) - float(selected["N"][k])
            for k in ("seed_1", "seed_2")
        ]
        for j, v in enumerate(diff, 1):
            match(v, r[f"seed_{j}_delta"])
        match(mean(diff), r["gain"])
        match(r["both_up"], int(min(diff) > 0))
        match(r["both_down"], int(max(diff) < 0))
        check(
            int(r["changed"]) == (r["K_final"] != r["N_final"]),
            "Wrong model comparison",
        )
        check(
            int(r["changed"]) or diff == [0, 0],
            "Identical programs have different scores",
        )

    def summarize(r, rows):
        for k in [
            "K",
            "N",
            "gain",
            "N_previous",
            "K_previous",
            "N_delta",
            "K_delta",
            "backup",
            "through5",
            "vs_backup",
            "vs_previous_N",
        ]:
            match(r[k], mean(float(z[k]) for z in rows))
        gains = [float(z["gain"]) for z in rows]
        check(
            [int(r[k]) for k in ("wins", "ties", "losses")]
            == [
                sum(v > tie_tolerance for v in gains),
                sum(abs(v) <= tie_tolerance for v in gains),
                sum(v < -tie_tolerance for v in gains),
            ],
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
        c = [r for r in data if r["choice"] != "backup"]
        expected = {
            "runs": len(data),
            "proposals": sum(bool(r["operator_sha"]) for r in data),
            "approved": sum(int(r["approved"]) for r in data),
            "offered": sum(bool(r["admitted"]) for r in data),
            "voted": sum(int(r["voted"]) for r in data),
            "direct": sum(r["choice"] == "direct" for r in c),
            "residual": sum(r["choice"] == "residual" for r in c),
            "challengers": len(c),
            "won": sum(int(r["sixth_won"]) for r in c),
            "both_seeds": sum(int(r["both_up"]) for r in c),
            "beats_backup": sum(int(r["beats_backup"]) for r in c),
            "distinct": len({r["program"] for r in c}),
            "unique_winners": len({r["program"] for r in c if r["sixth_won"] == "1"}),
            "papers": len({r["link"] for r in data if r["link"]}),
            "mechanisms": len({r["mechanism"] for r in data if r["mechanism"]}),
        }
        for k, v in expected.items():
            match(row[k], v)
    return float(families["all",]["gain"])


if __name__ == "__main__":
    print(
        f"84 validation histories and 42 pairs verified. Memory minus control {verify():+.8f} NDCG@10."
    )
