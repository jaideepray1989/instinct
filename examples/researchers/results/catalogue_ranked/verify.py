"""Verify the public tables with the standard library, including a sign enumeration."""

import csv
from itertools import product
from pathlib import Path
from statistics import mean, median

from ..signal_ranked.summarize import exact, match, panel, require

HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE / (name + ".csv")).open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, strict=True))


def table(name, keys, columns):
    entries = read(name)
    result = {tuple(r[k] for k in columns.split()): r for r in entries}
    require(
        len(entries) == len(result) and set(result) == set(keys),
        "Unexpected rows in " + name,
    )
    return result


def verify():
    tasks = sorted({r["task"] for r in read("paired")})
    require(
        len(tasks) == 14
        and all(
            sum(t.startswith("discovery." + f + ".") for t in tasks) == 7
            for f in ("dnn", "gr")
        ),
        "Expected seven DNN and seven GR tasks",
    )
    paired = table("paired", product(tasks, "123"), "task draw")
    decisions = table("decisions", product(tasks, "123", "NK"), "task draw arm")
    experiments = table(
        "experiments", product(tasks, "123", "NK", "123456"), "task draw arm edit"
    )
    packs = table("panels", product(tasks, "123", "NK", "12"), "task draw arm panel")
    sizes = table("sizes", product(tasks, "123", "NK", "0123456"), "task draw arm edit")
    validation = table("validation", product(tasks, "123"), "task draw")
    identities = {}
    changes = {}
    for (t, d), r in paired.items():
        for a in "NK":
            key = (t, d, a)
            entry = decisions[key]
            selected = int(r[a + "_edit"])
            require(
                0 <= selected <= 6 and selected == int(entry["selected"]),
                "Finalist mismatch",
            )
            diag = validation[t, d]
            chosen = entry["choice"]
            require(
                chosen == diag[a + "_choice"]
                and selected == int(diag[a + "_selected"]),
                "Validation summary changed",
            )
            require(
                (chosen != "backup") == int(entry["replaced"])
                and (chosen != "backup" and selected == 6)
                == int(entry["challenger_won"]),
                "Challenger mismatch",
            )
            seen = entry["recalled"].split()
            kept = entry["retained"].split()
            require(
                len(set(seen)) == len(seen) <= 4 and set(kept) <= set(seen),
                "Invalid evidence",
            )
            if a == "K" and int(entry["submitted"]):
                require(
                    {entry["anchor"], entry["operator"]} <= set(kept)
                    and entry["operator"] in entry["supported"].split(),
                    "Missing binding",
                )
            if a == "N":
                require(
                    not seen and not kept and not entry["operator"],
                    "Control saw memory",
                )
            for col in ("program", "parameters", "buffers"):
                require(
                    sizes[key + ("0",)][col] == sizes[t, d, "N", "0"][col],
                    "Incumbent changed",
                )
            scores = {0: float(entry["incumbent_validation"])}
            for j in "123456":
                step = experiments[key + (j,)]
                require(
                    int(step["selected"]) == int(int(j) == selected),
                    "Wrong selected edit",
                )
                require(
                    step["program"] == sizes[key + (j,)]["program"],
                    "Size record belongs to a different program",
                )
                if j != "6":
                    baseline = experiments[t, d, "N", j]
                    for col in ("program", "seed_a", "seed_b", "error", "hypothesis"):
                        require(
                            step[col] == baseline[col], "First five must be identical"
                        )
                else:
                    require(step["program"] == r[a + "_sixth"], "Wrong sixth program")
                if step["error"]:
                    require(
                        step["error"].startswith("TimeoutError:")
                        and not step["score"]
                        and int(j) != selected,
                        "Invalid timeout",
                    )
                    continue
                score = float(step["score"])
                scores[int(j)] = score
                match(score, mean([float(step["seed_a"]), float(step["seed_b"])]))
            require(
                selected in scores and 7 - len(scores) == int(r[a + "_invalid"]),
                "Invalid budget",
            )
            if selected:
                require(
                    experiments[key + (str(selected),)]["program"] == r[a + "_final"],
                    "Final program changed",
                )

            # All 14 tasks break a quality tie by smaller model, then by
            # greatest program digest. The official replay checks full locks.
            def priority(edit, key=key, scores=scores):
                size = sizes[key + (str(edit),)]
                return (
                    scores[edit] - scores[0],
                    -int(size["parameters"]) - int(size["buffers"]),
                    size["program"],
                )

            require(max(scores, key=priority) == selected, "Wrong validation winner")
            require(
                sizes[key + (str(selected),)]["program"] == r[a + "_final"],
                "Winner digest changed",
            )
            lead = max((j for j in scores if j < 6), key=priority)
            require(lead == int(diag["earlier_edit"]), "Wrong earlier leader")
            match(scores[lead], diag["earlier_mean"])
            if 6 in scores:
                match(scores[6] - scores[lead], diag[a + "_sixth_delta"])
                deltas = [
                    float(diag[a + suffix])
                    for suffix in ("_seed1_delta", "_seed2_delta")
                ]
                match(mean(deltas), diag[a + "_sixth_delta"])
                require(
                    int(diag[a + "_both_better"]) == (min(deltas) > 0),
                    "Seed count changed",
                )
                if lead > 0:
                    for column, value in zip(("seed_a", "seed_b"), deltas):
                        match(
                            float(experiments[key + ("6",)][column])
                            - float(experiments[key + (str(lead),)][column]),
                            value,
                        )
            match(max(scores.values()), scores[selected])
            match(entry["final_validation"], scores[selected])
            delta = scores[selected] - scores[0]
            match(entry["validation_delta"], delta)
            panels = []
            for j in "12":
                item = packs[key + (j,)]
                require(
                    identities.setdefault((d, j), item["pack"]) == item["pack"],
                    "Wrong panel",
                )
                for i in "123":
                    col = "incumbent_" + i
                    require(item[col] == packs[t, d, "N", j][col], "Incumbents differ")
                panels.append(panel(item))
            severe = any(v[1] for v in panels)
            confirmed = (
                not severe and delta >= 0.005 - 1e-12 and all(v[2] for v in panels)
            )
            require(
                int(r[a + "_severe"]) == severe
                and int(r[a + "_confirmed"]) == confirmed,
                "Flag mismatch",
            )
            match(r[a], -100 if severe else 100 * min(v[0] for v in panels))
        same = r["N_final"] == r["K_final"]
        require(
            int(r["same_finalist"]) == same and (not same or r["K"] == r["N"]),
            "Invalid paired scores",
        )
        require(int(diag["changed"]) == (not same), "Finalist comparison changed")
        match(
            float(decisions[t, d, "K"]["final_validation"])
            - float(decisions[t, d, "N"]["final_validation"]),
            diag["validation_leader_delta"],
        )
        changes[t, d] = float(r["K"]) - float(r["N"])
        match(changes[t, d], r["gain"])
    require(len(set(identities.values())) == 6, "Repeated panel ID")
    task_rows = table("tasks", [(t,) for t in tasks], "task")
    family_rows = table(
        "families", [(group,) for group in ("all", "dnn", "gr")], "group"
    )

    def check_group(row, group):
        for k in ("N", "K", "gain"):
            match(mean(float(v[k]) for v in group), row[k])
        ds = [float(v["gain"]) for v in group]
        match(median(ds), row["median"])
        require(
            [int(row[k]) for k in ("wins", "ties", "losses")]
            == [sum(x > 0 for x in ds), ds.count(0), sum(x < 0 for x in ds)],
            "Win counts changed",
        )

    draws = table("draws", product(("all", "dnn", "gr"), "123"), "group draw")
    omit = table("sensitivity", [(t,) for t in tasks], "omit")
    values = {}
    for t in tasks:
        row = task_rows[t,]
        group = [paired[t, d] for d in "123"]
        check_group(row, group)
        require(
            int(row["changed"]) == sum(1 - int(v["same_finalist"]) for v in group),
            "Finalist count changed",
        )
        values[t] = mean(changes[t, d] for d in "123")
        match(values[t], row["gain"])
    for t in tasks:
        match(
            mean(z for name, z in values.items() if name != t), omit[t,]["mean_without"]
        )
    for (family,), row in family_rows.items():
        ids = [t for t in tasks if family in ("all", t.split(".")[1])]
        require(len(ids) == int(row["tasks"]), "Family size changed")
        check_group(row, [task_rows[t,] for t in ids])
        for d in "123":
            check_group(draws[family, d], [paired[t, d] for t in ids])
    (summary,) = read("primary")
    for col, v in family_rows["all",].items():
        require(summary[col] == v, "Incorrect primary comparison")
    p = exact(list(values.values()))
    match(p, summary["p"])
    match(min(1, 10 * p), summary["bonferroni_10"])
    require(
        int(summary["n_nonzero"]) == sum(v != 0 for v in values.values()),
        "Changed test sample",
    )
    # The published percentile interval uses NumPy's PCG64. The exact
    # hypothesis test above only needs the Python standard library.
    try:
        import numpy as np
    except ImportError:
        print("Install NumPy to also reproduce the paired bootstrap interval.")
    else:
        sample = np.random.default_rng(673821).choice(
            list(values.values()), (100_000, len(tasks))
        )
        lo, hi = np.quantile(sample.mean(axis=1), [0.025, 0.975])
        match(summary["low"], lo)
        match(summary["high"], hi)
    print(
        f"Verified 504 edits and 168 panel measurements. Exact p = {p:.8f}, adjusted p = {min(1, 10 * p):.8f}."
    )


if __name__ == "__main__":
    verify()
