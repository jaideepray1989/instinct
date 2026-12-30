"""Reconstruct matched public results and audit a separate, costlier hindsight bound."""

import argparse
import csv
import re
from itertools import product
from math import sqrt
from pathlib import Path
from statistics import mean

from ..authored_ranked.verify import check, match, table
from ..matched_library import verify as previous

ROOT = Path(__file__).resolve().parent
EPS = previous.EPS
CONTROLS = ("U", "K0", "U0", "N", "X")
REFERENCE = (*CONTROLS, "M", "K")
DIAGNOSTICS = ("menu", "outside", "vote")


def read_profiles(root, tasks):
    profiles = table("profiles", "task block", root)
    pools = {}
    check(len(profiles) == 336, "Incomplete profile table")
    for t in tasks:
        family = t.split(".")[1]
        options = {b for task, b in profiles if task == t}
        check(
            len(options) == 24 and pools.setdefault(family, options) == options,
            "Changed catalogue",
        )
        for b in options:
            check(re.fullmatch("B[a-f0-9]{10}", b), "Bad label")
            p = profiles[t, b]
            previous.seeds(p, "initial", "mean")
            strength = float(p["alignment"])
            check(abs(strength) <= 0.25 + EPS, "Impossible alignment")
            match(float(p["mean"]) + sqrt(max(0.0, strength)), p["priority"])
    return pools


def prefix_scores(run, historical, t, d):
    fixed = [(run["incumbent"], previous.seeds(run, "inc_1", "inc_2"))]
    for i in "12345":
        z = historical[t, d, "N", i]
        control = historical[t, d, "M", i]
        check(
            z["program"] == control["program"]
            and previous.seeds(z, "seed_a", "seed_b")
            == previous.seeds(control, "seed_a", "seed_b"),
            "Different control prefix",
        )
        fixed.append((z["program"], previous.seeds(z, "seed_a", "seed_b")))
    last = historical[t, d, "M", "6"]
    scores = [mean(values) for _, values in fixed]
    scores.append(mean(previous.seeds(last, "seed_a", "seed_b")))
    current = max(scores)
    selected = [int(i) for i in "123456" if historical[t, d, "M", i]["selected"] == "1"]
    check(len(selected) <= 1, "Multiple selected models for M")
    match(scores[(selected or [0])[0]], current)
    return fixed, current


def audit_fork(r, fixed, seen):
    for k in ("program", "final", "fit", "commitment"):
        check(previous.is_digest(r[k]), "Bad fork digest")
    check(
        r["measurement"]
        in {"archive", "old/outcomes", "outcomes", "census", "invalid"},
        "Unknown measurement",
    )
    check(2 <= int(r["leader"]) <= 6, "Wrong leader")
    candidates = fixed.copy()
    if r["error"]:
        check(not (r["seed_1"] or r["seed_2"] or r["raw"]), "Score on failed fit")
    else:
        check(r["measurement"] != "invalid", "Invalid program scored")
        values = previous.seeds(r, "seed_1", "seed_2")
        match(mean(values), r["raw"])
        candidates.append((r["program"], values))
        identity = (r["task"], r["program"], values)
        check(seen.setdefault(r["fit"], identity) == identity, "Cache collision")
        source = r["task"], r["program"]
        check(seen.setdefault(source, r["fit"]) == r["fit"], "Cache identity changed")
    index = int(r["edit"])
    locked = previous.seeds(r, "retained_1", "retained_2")
    check(
        0 <= index < len(candidates) and candidates[index] == (r["final"], locked),
        "Invalid fork lock",
    )
    match(mean(locked), r["retained"])
    match(max(mean(scores) for _, scores in candidates), r["retained"])
    return mean(locked)


def measure_gap(row, arms, choices, forks):
    for a in "UK":
        select = choices[a]
        offered = {}
        for m in ("backup", "direct", "residual"):
            if not select[m]:
                continue
            b = "backup" if m == "backup" else select["block"]
            check((b, m) in forks, "Missing fork")
            r = forks[b, m]
            check(r["program"] == select[m], "Menu program changed")
            offered[m] = float(r["retained"])
        recommended = select["winner"]
        key = "backup" if recommended == "backup" else select["block"]
        pick = forks[key, recommended]
        run = arms[a]
        for col, field in (
            ("seed_1", "seed_1"),
            ("seed_2", "seed_2"),
            ("final", "final"),
            ("edit", "edit"),
            ("error", "error"),
            ("retained_1", "score_1"),
            ("retained_2", "score_2"),
        ):
            check(pick[col] == run[field], "Actual decision and fork disagree")
        match(offered[recommended], row[a])
        inside = max(offered.values())
        row[a + "_menu"] = inside
        row[a + "_outside"] = row["ceiling"] - inside
        row[a + "_vote"] = inside - row[a]
        match(row[a + "_outside"] + row[a + "_vote"], row["ceiling"] - row[a])


def sources(runs):
    """Follow the operator cache precedence for each program and task."""
    prior_runs = table("runs", "task draw arm", previous.ROOT)
    mapping = {}
    for name, data, arms in [
        ("archive", runs, "NX"),
        ("old/outcomes", prior_runs, "UK"),
        ("outcomes", runs, "UK"),
    ]:
        for (t, _, a), r in data.items():
            if a in arms:
                record = (name, r["seed_1"], r["seed_2"], r["error"])
                other = mapping.setdefault((t, r["sixth"]), record)
                check(other[1:] == record[1:], "Conflicting archived measurements")
    return mapping


def audit(root):
    pairs = previous.paired(root)
    old = {(r["task"], r["draw"]): r for r in previous.paired(previous.ROOT)}
    historical = table("experiments", "task draw arm edit", previous.ARCHIVE)
    profiles = read_profiles(root, {t for t, _ in old})
    census = table("census", "task draw block mode", root)
    check(len(census) == 2058, "Expected 49 forks on each of 42 histories")
    runs = table("runs", "task draw arm", root)
    menus = table("choices", "task draw arm", root)
    known = sources(runs)
    seen = {}
    for p in pairs:
        t, d = p["task"], p["draw"]
        for k in "NX":
            match(p[k], old[t, d][k])
        for k in "UK":
            p[k + "0"] = old[t, d][k]
        fixed, p["M"] = prefix_scores(runs[t, d, "N"], historical, t, d)
        keys = [
            ("backup", "backup"),
            *sorted(product(profiles[p["family"]], ("direct", "residual"))),
        ]
        check(all((t, d, b, m) in census for b, m in keys), "Missing catalogue fork")
        forks = {(b, m): census[t, d, b, m] for b, m in keys}
        for r in forks.values():
            archived = known.get((t, r["program"]))
            if archived:
                check(
                    (r["measurement"], r["seed_1"], r["seed_2"], r["error"])
                    == archived,
                    "Archive mismatch",
                )
            else:
                check(
                    r["measurement"] in ("census", "invalid"),
                    "Invalid measurement origin",
                )
        leaders = {int(v["leader"]) - 2 for v in forks.values()}
        check(len(leaders) == 1, "Leader mismatch")
        leader = leaders.pop()
        check(0 <= leader <= 4, "Bad leader")
        match(mean(fixed[leader][1]), max(mean(z[1]) for z in fixed[:5]))
        scores = {k: audit_fork(v, fixed, seen) for k, v in forks.items()}
        b, m = max(keys, key=scores.get)
        p["ceiling"] = scores[b, m]
        p["best_block"], p["best_mode"] = b, m
        p["backup"] = scores["backup", "backup"]
        p["through_five"] = max(mean(z[1]) for z in fixed)
        measure_gap(
            p,
            {a: runs[t, d, a] for a in "UK"},
            {a: menus[t, d, a] for a in "UK"},
            forks,
        )
        for a in REFERENCE:
            p["room_" + a] = p["ceiling"] - p[a]
            if a != "K":
                p["K_vs_" + a] = p["K"] - p[a]
    return pairs


def aggregate(rows, identity):
    result = previous.metrics(rows, rows, identity)
    cols = ["through_five", "backup", "ceiling", "U0", "K0", "M"]
    cols += [a + "_" + k for a, k in product("UK", DIAGNOSTICS)]
    for col in cols:
        result[col] = mean(r[col] for r in rows)
    for a in REFERENCE:
        room = "room_" + a
        result[room] = mean(r[room] for r in rows)
        result[room + "_count"] = sum(r[room] > EPS for r in rows)
        if a != "K":
            gap = "K_vs_" + a
            values = [r[gap] for r in rows]
            result[gap] = mean(values)
            w = sum(v > EPS for v in values)
            l = sum(v < -EPS for v in values)
            result[gap + "_wtl"] = f"{w}/{len(rows) - w - l}/{l}"
    return result


def signal_audit(root, tasks):
    """Exploratory only. Evaluate the training heuristic on distinct standalone fits."""
    profiles = table("profiles", "task block", root)
    census = table("census", "task draw block mode", root)
    output = []
    for task in tasks:
        t = task["task"]
        rows = {}
        for tid, block in profiles:
            if tid != t:
                continue
            repeated = [census[t, d, block, "direct"] for d in "123"]
            check(
                len({r["program"] for r in repeated}) == 1,
                "Standalone changed with draw",
            )
            scores = {r["raw"] for r in repeated if not r["error"]}
            check(len(scores) <= 1, "Inconsistent standalone scores")
            if scores:
                rows[block] = (
                    float(profiles[t, block]["priority"]),
                    float(next(iter(scores))),
                )
        check(len(rows) >= 2, "Insufficient standalone results")
        # Give half credit to a tie on priority. Omit pairs with tied final scores.
        better = [
            (a, b) for a, b in product(rows, repeat=2) if rows[a][1] - rows[b][1] > EPS
        ]
        check(better, "All fits tied")
        concordance = mean(
            0.5
            if abs(rows[a][0] - rows[b][0]) <= EPS
            else float(rows[a][0] > rows[b][0])
            for a, b in better
        )
        first = max(sorted(rows), key=lambda b: rows[b][0])
        best = max(sorted(rows), key=lambda b: rows[b][1])
        output.append(
            {
                "task": t,
                "family": task["family"],
                "successful": len(rows),
                "pairs": len(better),
                "concordance": concordance,
                "priority_block": first,
                "validation_of_priority": rows[first][1],
                "rank_of_priority": 1
                + sum(v[1] > rows[first][1] + EPS for v in rows.values()),
                "best_direct": best,
                "validation_best_direct": rows[best][1],
            }
        )
    return output


def calculate(root=ROOT):
    pairs = audit(root)
    tasks = [
        aggregate(
            [p for p in pairs if p["task"] == t], {"task": t, "family": t.split(".")[1]}
        )
        for t in sorted({p["task"] for p in pairs})
    ]
    groups = [aggregate(tasks, {"group": "all"})]
    groups += [
        aggregate([p for p in tasks if p["family"] == f], {"group": f})
        for f in ("dnn", "gr")
    ]
    groups += [
        aggregate([p for p in pairs if p["draw"] == d], {"group": "draw" + d})
        for d in "123"
    ]
    omit = [
        {
            "omitted": t["task"],
            **{
                "K_vs_" + a: mean(p["K_vs_" + a] for p in tasks if p != t)
                for a in REFERENCE
                if a != "K"
            },
        }
        for t in tasks
    ]
    return {
        "pairs": pairs,
        "tasks": tasks,
        "groups": groups,
        "omit": omit,
        "signals": signal_audit(root, tasks),
    }


def advance(results):
    return previous.advance(results) and all(
        row["K_vs_" + a] > EPS for row in results["groups"][:3] for a in CONTROLS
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
            check(
                list(csv.reader(f))
                == [list(rows[0]), *[list(map(str, r.values())) for r in rows]],
                "Changed " + name,
            )
    return results["groups"][0]["K_vs_U"], advance(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    if parser.parse_args().write:
        write()
    print(verify())
