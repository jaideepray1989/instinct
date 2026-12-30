"""Verify public residual rankings and compare six-edit choices with matched Max."""

import argparse
import csv
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean

from ..authored_ranked.verify import check, match, table
from ..matched_library import verify as matched
from ..readout import verify as readout

ROOT = Path(__file__).resolve().parent
EPS = matched.EPS
CONTROLS = ("N", "U", "X", "M", "K0", "U0")
DIAGNOSTICS = (
    "best_residual_rank",
    "proxy_top",
    "residual_mean",
    "concordance",
    "U_rank",
    "K_rank",
)


def diagnostics(profile, residuals, choices):
    """Compare signed training signals to raw residual scores, before the lock."""
    check(
        len(profile) == 24 and profile.keys() == residuals.keys(),
        "Incomplete residual profile",
    )
    signals = {}
    for block, row in profile.items():
        signal = float(row["signal"])
        novelty = float(row["novelty"])
        check(
            isfinite(signal) and 0 <= novelty <= 1 + EPS,
            "Invalid signal or novelty",
        )
        signals[block] = signal
    order = sorted(profile, key=lambda b: (-signals[b], b))
    ranks = {b: i for i, b in enumerate(order, 1)}
    check(
        all(profile[b]["rank"] == str(ranks[b]) for b in order),
        "Incorrect ordering by signal",
    )
    # Every residual in the frozen census has a successful two-seed fit.
    raw = {b: float(row["raw"]) for b, row in residuals.items()}
    best = min(raw, key=lambda b: (-raw[b], b))
    better = [(a, b) for a, b in product(order, repeat=2) if raw[a] - raw[b] > EPS]
    check(better, "All residuals tied")
    # Ignore raw ties and split credit on tied proxy values. Use the retained
    # score only when asking what would survive the six-edit validation lock.
    concordance = mean(
        0.5 if abs(signals[a] - signals[b]) <= EPS else float(signals[a] > signals[b])
        for a, b in better
    )
    result = {
        "top_block": order[0],
        "best_residual": best,
        "best_residual_rank": ranks[best],
        "proxy_top": float(residuals[order[0]]["retained"]),
        "residual_mean": mean(float(r["retained"]) for r in residuals.values()),
        "concordance": concordance,
    }
    for a in "UK":
        block = choices[a]["block"]
        check(not block or block in ranks, "Chosen block missing from profile")
        result[a + "_rank"] = ranks[block] if block else 0
    return result


def audit(root):
    pairs = matched.paired(root)
    # The readout audit independently checks all forks, seeds and retained models.
    prior = {(p["task"], p["draw"]): p for p in readout.audit(readout.ROOT)}
    census = table("census", "task draw block mode", readout.ROOT)
    archive = table("runs", "task draw arm", readout.ROOT)
    profiles = table("profiles", "task draw block", root)
    runs = table("runs", "task draw arm", root)
    choices = table("choices", "task draw arm", root)
    check(
        profiles.keys() == {(t, d, b) for t, d, b, m in census if m == "residual"},
        "Residual catalogue changed",
    )
    for p in pairs:
        t, d = p["task"], p["draw"]
        before = prior[t, d]
        for a in "NX":
            match(p[a], before[a])
            check(runs[t, d, a] == archive[t, d, a], "Historical control changed")
        for a in "UK":
            p[a + "0"] = before[a]
        for k in ("M", "ceiling", "best_block", "best_mode", "backup", "through_five"):
            p[k] = before[k]
        forks = {
            (b, m): z
            for (task, draw, b, m), z in census.items()
            if (task, draw) == (t, d)
        }
        menus = {a: choices[t, d, a] for a in "UK"}
        readout.measure_gap(p, {a: runs[t, d, a] for a in "UK"}, menus, forks)
        for a in readout.REFERENCE:
            p["room_" + a] = p["ceiling"] - p[a]
            if a != "K":
                p["K_vs_" + a] = p["K"] - p[a]
        residuals = {b: r for (b, m), r in forks.items() if m == "residual"}
        profile = {b: profiles[t, d, b] for b in residuals}
        p.update(diagnostics(profile, residuals, menus))
    return pairs


def aggregate(rows, identity):
    result = readout.aggregate(rows, identity)
    for key in DIAGNOSTICS:
        result[key] = mean(r[key] for r in rows)
    return result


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
                for a in CONTROLS
            },
        }
        for t in tasks
    ]
    return {"pairs": pairs, "tasks": tasks, "groups": groups, "omit": omit}


def advance(results):
    """A development gate. Passing this check cannot establish significance."""
    return (
        all(
            group["K_vs_" + a] > EPS
            for group in results["groups"][:3]
            for a in CONTROLS
        )
        and sum(abs(t["K_vs_N"]) > EPS for t in results["tasks"]) >= 9
        and all(r["K_vs_N"] > EPS for r in results["omit"])
    )


def write(root=ROOT):
    for name, rows in calculate(root).items():
        with (root / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def verify(root=ROOT):
    results = calculate(root)
    for name, rows in results.items():
        with (root / (name + ".csv")).open(encoding="utf-8", newline="") as f:
            check(
                list(csv.reader(f))
                == [list(rows[0]), *[list(map(str, r.values())) for r in rows]],
                "Changed " + name,
            )
    return results["groups"][0]["K_vs_N"], advance(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    if parser.parse_args().write:
        write()
    print(verify())
