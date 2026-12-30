"""Rebuild public selection and ceiling comparisons from the option table."""

import csv
from collections import Counter
from itertools import product
from math import isclose
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def number(x, y):
    check(
        isclose(float(x), float(y), rel_tol=0, abs_tol=1e-12),
        "Inconsistent public measurement",
    )


def table(name, fields):
    with (ROOT / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, strict=True))
    keyed = {tuple(row[k] for k in fields.split()): row for row in rows}
    check(len(rows) == len(keyed), "Duplicate " + name + " key")
    return keyed


def verify():
    menus = table("reviews", "task draw arm")
    rows = table("options", "task draw arm label")
    pairs = table("paired", "task draw")
    tasks = table("tasks", "task")
    means = table("means", "group")
    coverage = table("coverage", "arm group")
    ids = [key[0] for key in tasks]
    groups = ("all", "dnn", "gr")
    check(
        len(ids) == 14
        and all(
            sum(t.startswith("discovery." + f + ".") for t in ids) == 7
            for f in groups[1:]
        ),
        "Task set changed",
    )
    for entries, keys in (
        (menus, product(ids, "123", "NK")),
        (pairs, product(ids, "123")),
        (means, product(groups)),
        (coverage, product("NK", groups)),
    ):
        check(set(entries) == set(keys), "Missing or extra comparison")
    check(
        len(rows) == 245 and {k[:3] for k in rows} == set(menus),
        "Unexpected decision set",
    )
    fits = {}
    for (task, d, a), menu in menus.items():
        offered = [o for k, o in rows.items() if k[:3] == (task, d, a)]
        offered.sort(key=lambda x: int(x["rank"]))
        check(
            len(offered) == int(menu["options"])
            and [int(o["rank"]) for o in offered] == list(range(1, len(offered) + 1)),
            "Invalid rank order",
        )
        check(len({o["program"] for o in offered}) == len(offered), "Repeated option")
        for o in offered:
            check(o["family"] == task.split(".")[1] and not o["error"], "Bad receipt")
            base = mean(float(o[c]) for c in ("seed_one", "seed_two"))
            number(base, o["base"])
            number(base, menu["base"])
            number(
                base + mean(float(o[c]) for c in ("delta_one", "delta_two")), o["raw"]
            )
            number(max(base, float(o["raw"])), o["locked"])
            fit = (task, o["program"], o["raw"], o["measurement"])
            check(
                fits.setdefault(o["protocol_fit"], fit) == fit, "Inconsistent fit reuse"
            )
        (backup,) = [o for o in offered if o["option"] == "backup"]
        best = max(offered, key=lambda o: float(o["locked"]))
        voted = offered[0]
        (adjusted,) = [o for o in offered if o["calibrated"] == "1"]
        predicted = max(offered, key=lambda o: float(o["relative_score"]))
        expected = predicted if float(menu["minimum_gap"]) >= 0.02 else voted
        check(
            adjusted == expected and int(menu["training_tasks"]) == 13,
            "Invalid cross-task choice",
        )
        check(
            best["hindsight"] == "1" and sum(int(o["hindsight"]) for o in offered) == 1,
            "Wrong hindsight best",
        )
        for name, choice in (
            ("vote", voted),
            ("calibrated", adjusted),
            ("backup", backup),
            ("ceiling", best),
        ):
            number(menu[name], choice["locked"])
            if name != "backup":
                field = "best_option" if name == "ceiling" else name + "_option"
                check(choice["option"] == menu[field], "Wrong option label")
        check(int(menu["switched"]) == (voted != adjusted), "Invalid override")
        check(
            int(menu["robust_available"])
            == any(
                min(float(o[x]) for x in ("delta_one", "delta_two")) > 0
                for o in offered
            ),
            "Wrong seed agreement",
        )
        number(float(best["locked"]) - float(voted["locked"]), menu["regret"])
        number(
            float(adjusted["locked"]) - float(voted["locked"]),
            menu["calibration_effect"],
        )
    check(
        Counter(v[-1] for v in fits.values()) == {"archive": 89, "offline": 66},
        "Fit count changed",
    )
    for (task, d), pair in pairs.items():
        check(pair["family"] == task.split(".")[1], "Wrong architecture")
        for a in "NK":
            menu = menus[task, d, a]
            for col in ["base", "backup"]:
                number(pair[col], menu[col])
            for col in [
                "vote",
                "calibrated",
                "ceiling",
                "regret",
                "calibration_effect",
            ]:
                number(pair[a + "_" + col], menu[col])
        for k, x, y in [
            ("vote_gap", "K_vote", "N_vote"),
            ("calibrated_gap", "K_calibrated", "N_calibrated"),
            ("calibrated_vs_original", "K_calibrated", "N_vote"),
            ("menu_gap", "K_ceiling", "N_ceiling"),
            ("best_vs_vote", "K_ceiling", "N_vote"),
        ]:
            number(float(pair[x]) - float(pair[y]), pair[k])

    def aggregate(row, source):
        for k in list(next(iter(pairs.values())))[3:]:
            number(mean(float(x[k]) for x in source), row[k])

    for (t,), r in tasks.items():
        check(r["family"] == t.split(".")[1], "Wrong family")
        aggregate(r, [pairs[t, d] for d in "123"])
    for (f,), r in means.items():
        aggregate(r, [v for v in tasks.values() if f in ("all", v["family"])])
        for a in "NK":
            m = [
                r
                for k, r in menus.items()
                if k[2] == a and f in ("all", k[0].split(".")[1])
            ]
            c = coverage[a, f]
            check(int(c["menus"]) == len(m), "Missing menu")
            for field in ("switched", "robust_available"):
                number(c[field], sum(int(z[field]) for z in m))
            for field, left, right in [
                ("improvable", "ceiling", "base"),
                ("votes_helped", "vote", "base"),
                ("missed", "ceiling", "vote"),
            ]:
                number(c[field], sum(float(z[left]) > float(z[right]) for z in m))
            number(c["no_improvement"], len(m) - int(c["improvable"]))
            number(c["changed_scores"], sum(z["calibrated"] != z["vote"] for z in m))
    return float(means["all",]["K_regret"])


if __name__ == "__main__":
    print(
        f"Verified 245 options and 84 ballots. Memory ranking headroom {verify():.8f} NDCG@10."
    )
