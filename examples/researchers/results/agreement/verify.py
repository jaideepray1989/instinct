"""Rebuild the public audit from the per-option and per-initialization ledgers."""

import csv
from itertools import product
from pathlib import Path
from statistics import mean

from ..authored_ranked.verify import check, match, table

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT.parent / "contrast_ranked"
EPS = 1e-12
SCORES = (
    "max",
    "N_vote",
    "K_vote",
    "N_rule",
    "K_rule",
    "N_best",
    "K_best",
    "vote_gap",
    "rule_gap",
    "best_gap",
    "N_change",
    "K_change",
    "K_vs_max",
    "K_vs_old_N",
    "K_ceiling_vs_old_N",
    "N_missed",
    "K_missed",
)


def _support(rows, reference):
    return sum(
        float(r["alignment"]) > 0
        and all(float(r[k]) > float(z[k]) + EPS for k in ("ndcg", "alignment"))
        for r, z in zip(rows, reference, strict=True)
    )


def _profile(rows):
    check(
        all(
            -1 <= float(r["alignment"]) <= 1 and 0 <= float(r["ndcg"]) <= 1
            for r in rows
        ),
        "Invalid training measurement",
    )
    return rows


def _summary(label, rows):
    v = {k: mean(z[k] for z in rows) for k in SCORES}
    for col in ("rule_gap", "vote_gap", "best_gap", "K_ceiling_vs_old_N"):
        diffs = [r[col] for r in rows]
        v[col + "_wtl"] = "/".join(
            str(n)
            for n in (
                sum(x > EPS for x in diffs),
                sum(abs(x) <= EPS for x in diffs),
                sum(x < -EPS for x in diffs),
            )
        )
    return {**label, **v}


def calculate(root=ROOT):
    options = table("options", "task draw arm label", root)
    profiles = table("profiles", "task draw arm label init", root)
    previous = table("paired", "task draw", ARCHIVE)
    choices = table("decisions", "task draw arm", ARCHIVE)
    originals = table("backup", "task draw", ARCHIVE)
    cases = sorted({t for t, _ in previous})
    check(
        len(cases) == 14 and set(previous) == set(product(cases, "123")),
        "Missing task or draw",
    )
    check(len(options) == 250 and len(profiles) == 747, "Missing or extra records")
    check(
        len(
            {
                v["protocol_fit"]
                for v in options.values()
                if v["measurement"] == "offline"
            }
        )
        == 149,
        "Changed cost",
    )
    pairs = []
    detail = []
    fits = {}
    used = set()
    for t, d in sorted(previous):
        past = previous[t, d]
        base = originals[t, d]
        meta = {"task": t, "family": t.split(".")[1], "draw": d}
        scores = {**meta, "max": float(base["locked"])}
        for arm in "NK":
            key = t, d, arm
            dec = choices[key]
            items = sorted(
                (x for k, x in options.items() if k[:3] == key),
                key=lambda v: int(v["rank"]),
            )
            forms = {
                "backup",
                *(x.split(".")[-1] for x in dec["admitted"].split("|") if x),
            }
            check(
                len(items) == len(forms) and {v["form"] for v in items} == forms,
                "Incomplete menu",
            )
            first = items[0]
            check(first["program"] == dec["program"], "Changed archived selection")
            match(first["retained"], past[arm])
            init = {}
            for i, v in enumerate(items, 1):
                label = v["label"]
                check(
                    int(v["rank"]) == i and v["vote"] == str(int(i == 1)),
                    "Invalid vote",
                )
                check(
                    v["family"] == meta["family"] and len(v["commitment"]) == 64,
                    "History mismatch",
                )
                check(
                    v["mechanism"]
                    == (dec["mechanism"] if v["form"] != "backup" else ""),
                    "Wrong mechanism",
                )
                check(v["measurement"] in ("archive", "offline"), "Unknown measurement")
                fit = tuple(
                    v[k]
                    for k in (
                        "task",
                        "program",
                        "measurement",
                        "seed_1",
                        "seed_2",
                        "raw",
                        "error",
                    )
                )
                check(
                    fits.setdefault(v["protocol_fit"], fit) == fit,
                    "Conflicting cached measurement",
                )
                if v["form"] == "backup":
                    check(
                        v["program"] == base["program"]
                        and v["measurement"] == "archive",
                        "Changed Max choice",
                    )
                    match(v["retained"], base["locked"])
                    match(v["raw"], base["raw"])
                if v["error"]:
                    check(
                        v["error"].startswith("TimeoutError:") and not v["raw"],
                        "Unexpected failure",
                    )
                    raw = -1
                else:
                    raw = float(v["raw"])
                    match(raw, mean(float(v[k]) for k in ("seed_1", "seed_2")))
                match(v["retained"], max(float(base["base"]), raw))
                check(0 <= int(v["edit"]) <= 6, "Invalid selected edit")
                for j, suffix in enumerate(("one", "two"), 1):
                    target = (
                        v[f"seed_{j}"] if v["edit"] == "6" else base["seed_" + suffix]
                    )
                    match(v[f"retained_{j}"], target)
                match(
                    v["retained"],
                    mean(float(v[k]) for k in ("retained_1", "retained_2")),
                )
                if len(items) > 1:
                    keys = [(*key, label, s) for s in ("712", "913", "1579")]
                    used.update(keys)
                    check(
                        all(
                            k in profiles
                            and profiles[k]["program"] == v["program"]
                            and profiles[k]["family"] == meta["family"]
                            for k in keys
                        ),
                        "Wrong or missing training measurement",
                    )
                    init[label] = _profile([profiles[k] for k in keys])
            selected = first
            for v in items[1:]:
                n = _support(init[v["label"]], init[first["label"]])
                match(v["support"], n)
                if n >= 2 and selected is first:
                    selected = v
            check(
                all(v["rule"] == str(int(v is selected)) for v in items),
                "Decision rule changed",
            )
            best = max(items, key=lambda r: float(r["retained"]))
            old, new, top = (float(z["retained"]) for z in (first, selected, best))
            scores.update(
                {
                    arm + "_vote": old,
                    arm + "_rule": new,
                    arm + "_best": top,
                    arm + "_change": new - old,
                    arm + "_missed": top - old,
                }
            )
            detail.append(
                {
                    **meta,
                    "arm": arm,
                    "menu": len(items),
                    "original": first["form"],
                    "selected": selected["form"],
                    "best": best["form"],
                    "max": scores["max"],
                    "vote": old,
                    "rule": new,
                    "ceiling": top,
                    "missed": top - old,
                    "effect": new - old,
                    "changed": int(first is not selected),
                    "better_available": int(top > scores["max"] + EPS),
                    "better_picked": int(old > scores["max"] + EPS),
                    "better_after_rule": int(new > scores["max"] + EPS),
                    "both_seeds_possible": int(
                        any(
                            v["form"] != "backup"
                            and not v["error"]
                            and all(
                                float(v[f"seed_{j}"])
                                > float(base["seed_" + suffix]) + EPS
                                for j, suffix in enumerate(("one", "two"), 1)
                            )
                            for v in items
                        )
                    ),
                }
            )
        for name in ("vote", "rule", "best"):
            scores[name + "_gap"] = scores["K_" + name] - scores["N_" + name]
        scores.update(
            K_vs_max=scores["K_rule"] - scores["max"],
            K_vs_old_N=scores["K_rule"] - scores["N_vote"],
            K_ceiling_vs_old_N=scores["K_best"] - scores["N_vote"],
        )
        match(
            scores["vote_gap"],
            scores["best_gap"] + scores["N_missed"] - scores["K_missed"],
        )
        pairs.append(scores)
    check(set(profiles) == used, "Unmatched training profiles")
    tasks = [
        _summary(
            {"task": t, "family": t.split(".")[1]}, [z for z in pairs if z["task"] == t]
        )
        for t in cases
    ]
    groups = [
        _summary({"group": g}, [z for z in tasks if g in ("all", z["family"])])
        for g in ("all", "dnn", "gr")
    ]
    draws = [_summary({"draw": d}, [z for z in pairs if z["draw"] == d]) for d in "123"]
    omit = [
        _summary({"omitted": t}, [z for z in tasks if z["task"] != t]) for t in cases
    ]
    return {
        "menus": detail,
        "pairs": pairs,
        "tasks": tasks,
        "groups": groups,
        "draws": draws,
        "omit": omit,
    }


def write(destination, root=ROOT):
    for name, rows in calculate(root).items():
        with (destination / (name + ".csv")).open(
            "w", encoding="utf-8", newline=""
        ) as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


def verify(root=ROOT):
    results = calculate(root)
    for name, expected in results.items():
        with (root / (name + ".csv")).open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        check(len(rows) == len(expected), "Changed denominator")
        for row, target in zip(rows, expected, strict=True):
            check(row.keys() == target.keys(), "Changed columns")
            for k, v in target.items():
                if isinstance(v, str):
                    check(row[k] == v, f"{name} mismatch in {k}")
                else:
                    match(row[k], v)
    n = sum(abs(r["rule_gap"]) > EPS for r in results["tasks"])
    passed = (
        n >= 9
        and all(
            r[k] > 0
            for r in results["groups"]
            for k in ("rule_gap", "K_vs_max", "K_vs_old_N", "K_change")
        )
        and all(r["rule_gap"] > 0 for r in results["omit"])
    )
    return results["groups"][0]["rule_gap"], passed


if __name__ == "__main__":
    gap, passed = verify()
    print(
        f"Verified 250 options, 84 menus and 42 pairs. Rule difference {gap:+.8f}. Advance = {passed}."
    )
