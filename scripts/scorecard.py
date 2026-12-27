"""Rebuild the complementary-generation comparison from the two public tables."""

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

DATA = Path(__file__).resolve().parents[1] / "results" / "complementary"
PLAN_COUNT = 175
POLICIES = ("plain", "independent", "evidence", "complementary")


def flag(row, key):
    if row[key] not in ("0", "1"):
        raise ValueError(f"Expected a binary outcome for {key}")
    return int(row[key])


def verify_refits(row):
    """Apply the live benchmark's paired-seed scoring to saved measurements."""
    from benchmark.autoresearch import challenge, engine

    task, metric = row["task"], row["metric"]
    pick = int(row["pick"])
    if metric != engine.TASKS[task].metric or not 2 <= pick <= 8:
        raise ValueError(f"{task} has an invalid metric or selected trial")

    def values(prefix, n):
        return [float(row[prefix + str(i)]) for i in range(1, n + 1)]

    validation = {i: values(f"t{i}_val", 2) for i in range(2, 9)}
    best = max if metric == "ndcg@10" else min
    if mean(validation[pick]) != best(map(mean, validation.values())):
        raise ValueError(f"{task} did not select a validation leader")
    val = challenge.compare_scores(metric, validation[2], validation[pick])
    packs = [
        challenge.compare_scores(
            metric, values(f"pack{i}_incumbent", 3), values(f"pack{i}_final", 3)
        )
        for i in (1, 2)
    ]
    severe = any(p["severe"] for p in packs)
    confirmed = (
        not severe
        and val["delta"] >= val["minimum"] - 1e-12
        and all(p["delta"] >= p["minimum"] - 1e-12 and p["wins"] >= 2 for p in packs)
    )
    supported = confirmed and all(
        p["interval"][0] >= p["minimum"] - 1e-12 for p in packs
    )
    points = -100 if severe else 100 * min(p["headroom_fraction"] for p in packs)
    if (
        confirmed != flag(row, "confirmed")
        or supported != flag(row, "supported")
        or not math.isclose(points, float(row["points"]), abs_tol=1e-10)
    ):
        raise ValueError(f"{task} / {row['policy']} disagrees with the paired scores")


def discovery(rows, verify):
    by_task = defaultdict(dict)
    for row in rows:
        task, policy = row["task"], row["policy"]
        case = by_task[task]
        if (
            not task.startswith("discovery.")
            or policy in case
            or policy not in POLICIES
            or row["edits"] != "6"
            or row["invalid"] != "0"
        ):
            raise ValueError(f"Unexpected Discovery record for {task} / {policy}")
        if verify:
            verify_refits(row)
        case[policy] = {
            "confirmed": flag(row, "confirmed"),
            "supported": flag(row, "supported"),
            "points": float(row["points"]),
        }
    if len(by_task) != 50 or any(set(c) != set(POLICIES) for c in by_task.values()):
        raise ValueError("Expected all four policies for each of 50 tasks")
    return list(by_task.values())


def proposals(rows):
    cases = {}
    for row in rows:
        if not row["id"] or row["id"] in cases:
            raise ValueError("Expected unique plan IDs")
        case = {"family": row["family"]}
        hits = [flag(row, f"P{i}_hit") for i in range(1, 6)]
        for policy in POLICIES:
            added, extra, unmatched = (
                (0, 0, 0)
                if policy == "plain"
                else (
                    flag(row, f"{policy}_{name}")
                    for name in ("appended", "extra_hit", "unmatched")
                )
            )
            if extra + unmatched > added:
                raise ValueError(f"Inconsistent optional idea for {row['id']}")
            case[policy] = {
                "win1": hits[0],
                "win5": max(hits),
                "appended": added,
                "expanded": max(*hits, extra),
                "recovered": int(extra and not any(hits)),
                "unmatched": unmatched,
            }
        cases[row["id"]] = case
    if len(cases) != PLAN_COUNT:
        raise ValueError(f"Expected {PLAN_COUNT} plans")
    return list(cases.values())


def paired(rows, key, bootstrap):
    out = {}
    if bootstrap:
        import numpy as np

        # Keep each plan family's full history together during resampling.
        groups = defaultdict(list)
        for i, row in enumerate(rows):
            groups[row.get("family", i)].append(i)
        units = [groups[k] for k in sorted(groups)]
        draws = np.random.default_rng(73105).integers(
            len(units), size=(20000, len(units))
        )
        sizes = np.array(list(map(len, units)))[draws].sum(axis=1)
    for base in POLICIES[:-1]:
        delta = [row["complementary"][key] - row[base][key] for row in rows]
        diff = {
            "wins": delta.count(1),
            "losses": delta.count(-1),
            "ties": delta.count(0),
        }
        if bootstrap:
            values = np.array([sum(delta[i] for i in u) for u in units])
            diff["ci95"] = np.percentile(
                values[draws].sum(axis=1) / sizes, [2.5, 97.5]
            ).tolist()
        out[base] = diff
    return out


def scorecard(verify=False):
    result = {}
    for name, metric in (("discovery", "confirmed"), ("plans", "expanded")):
        data = DATA / (name + ".csv")
        with data.open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            rows = (
                discovery(reader, verify) if name == "discovery" else proposals(reader)
            )
        result[name] = {
            "n": len(rows),
            "sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
            "policies": {
                p: {
                    key: (mean if key == "points" else sum)(r[p][key] for r in rows)
                    for key in rows[0][p]
                }
                for p in POLICIES
            },
            "complementary_vs": paired(rows, metric, verify),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Recompute refits and paired intervals with the CPU dependencies",
    )
    parser.add_argument(
        "--json", action="store_true", help="Print machine-readable results"
    )
    args = parser.parse_args()
    try:
        result = scorecard(args.verify)
    except ModuleNotFoundError as exc:
        if exc.name not in {"numpy", "scipy", "torch", "sklearn"}:
            raise
        parser.error(
            "For --verify use python -m pip install -r benchmark/autoresearch/requirements.txt"
        )
    expected = json.loads((DATA / "summary.json").read_text(encoding="utf-8"))
    if not args.verify:
        for section in expected.values():
            for pair in section["complementary_vs"].values():
                del pair["ci95"]
    if result != expected:
        raise SystemExit(
            "Scorecard differs from the published study. Check inputs and scoring rules."
        )
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    print(
        "Astra Max           Confirmed  Supported  Mean points  Plan coverage  Recovered"
    )
    misses = PLAN_COUNT - result["plans"]["policies"]["plain"]["win5"]
    for p in POLICIES:
        d = result["discovery"]["policies"][p]
        r = result["plans"]["policies"][p]
        print(
            f"{p:18} {d['confirmed']:5}/50 {d['supported']:7}/50 {d['points']:11.2f}"
            f" {r['expanded']:9}/{PLAN_COUNT} {r['recovered']:7}/{misses}"
        )
    if args.verify:
        print(
            "Verified 200 selections, paired refit scores and 95% bootstrap intervals."
        )


if __name__ == "__main__":
    main()
