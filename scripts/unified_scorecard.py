"""Recompute the unified study. Add --verify to rescore paired private refits."""

import argparse
import csv
import hashlib
import json
import math
import random
from statistics import mean

from modelgrove.memory.utility_ranker import reward
from scripts import utility_scorecard as utility
from scripts.scorecard import PLAN_COUNT, flag, verify_refits
from scripts.utility_scorecard import ORDERS, require, verify_pair

ROOT = utility.ROOT.parent / "unified"
REFERENCES = ("plain", "evidence", "contextual")
POLICIES = REFERENCES + ("unified", "uncertainty", "exploration")


def index(name, size, *extra):
    fields = ("order", "policy", "position", *extra)
    rows = {}
    with (ROOT / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = tuple(row[k] for k in fields)
            require(key not in rows, f"Duplicate {name} key {key}")
            rows[key] = row
    require(len(rows) == size * len(POLICIES) * len(ORDERS), f"Wrong {name} size")
    return rows


def locked(row):
    return row[f"t{row['pick']}_program"]


def check_measurements(row, validation, refits):
    """A program on a particular task must reuse all its paired measurements."""
    task, metric = row["task"], row["metric"]
    require(row["edits"] == "6" and row["invalid"] == "0", "Incomplete edit budget")
    require(metric in ("ndcg@10", "rmse", "nll"), "Invalid metric")

    def check(cache, trial, fields):
        key = task, row[f"t{trial}_program"]
        values = tuple(float(row[k]) for k in fields)
        require(key[1] and all(map(math.isfinite, values)), f"Missing data for {key}")
        require(
            cache.setdefault(key, values) == values, f"Inconsistent scores for {key}"
        )
        return mean(values)

    scores = {
        str(i): check(validation, i, (f"t{i}_val1", f"t{i}_val2")) for i in range(2, 9)
    }
    best = max if metric == "ndcg@10" else min
    require(
        scores.get(row["pick"]) == best(scores.values()), "Invalid validation leader"
    )
    for trial, name in (("2", "incumbent"), (row["pick"], "final")):
        check(refits, trial, (f"pack{p}_{name}{s}" for p in (1, 2) for s in (1, 2, 3)))


def check_plan(row, question):
    """Score both appending the reserve and replacing the fifth original choice."""
    require(
        all(row[k] == question[k] for k in ("id", "family", "track")),
        "Unexpected prompt",
    )
    extra = row["extra"]
    require(extra in ("0", "1", "2"), "Invalid reserve choice")
    hits = [flag(question, f"p{i}") for i in range(1, 6)]
    base = max(hits)
    added = flag(question, "m" + extra) if extra != "0" else 0
    fixed = max(*hits[:4], added) if extra != "0" else base
    expected = {
        "top1": hits[0],
        "top5": base,
        "extra_hit": added,
        "expanded": max(base, added),
        "recovered": added * (1 - base),
        "fixed5": fixed,
        "displaced": base * (1 - fixed),
    }
    for key, value in expected.items():
        require(flag(row, key) == value, f"Wrong {key} for {row['id']}")


def verify_choice(row, applied):
    """Check the comparison with the protected draft for either type of decision."""
    if row["policy"] in REFERENCES or row["basis"] == "independent":
        return
    gap = row.get("challenger_gap", row.get("gap"))
    if not gap:
        require(not applied and row["basis"] == "keep", "Empty reserve selected")
        return
    gap, margin = float(gap), float(row["margin"])
    diff = float(row["challenger_score"]) - float(row["original_score"])
    require(math.isclose(diff, gap, abs_tol=1e-12) and margin > 0, "Bad score gap")
    if row["basis"] == "explore":
        require(
            row["policy"] == "exploration" and applied and abs(gap) <= margin,
            "Invalid exploration",
        )
        return
    replace = gap > (margin if row["policy"] == "uncertainty" else 0)
    require(
        applied == replace and row["basis"] == ("replace" if replace else "keep"),
        "Invalid replacement",
    )


def trial_diagnostics(rows, actions, discovery):
    """Count all validation rewards and matched comparisons with plain drafts."""
    counts = [0, 0, 0]
    paired = [0, 0, 0]
    uses = {
        (a["order"], a["task"], int(a["step"])) for a in actions if flag(a, "applied")
    }

    def fits(r, i):
        return [float(r[f"t{i}_val{j}"]) for j in (1, 2)]

    for r in rows:
        control = discovery[r["order"], "plain", r["position"]]
        sign = 1 if r["metric"] == "ndcg@10" else -1
        for i in range(3, 9):
            before = 2 * ((i - 1) // 2)
            leader = max(range(2, before + 1), key=lambda k: sign * mean(fits(r, k)))
            reference = fits(r, leader)
            margin = 0.005 if sign == 1 else max(1e-9, 0.03 * abs(mean(reference)))
            gains = [sign * (a - b) for a, b in zip(fits(r, i), reference)]
            counts[1 - reward(gains, margin)] += 1
            if (r["order"], r["task"], i) in uses and all(
                r[f"t{k}_program"] == control[f"t{k}_program"] for k in range(3, i)
            ):
                change = sign * (mean(fits(r, i)) - mean(fits(control, i)))
                paired[1 - (change > 0) + (change < 0)] += 1
    return {"all_rewards": counts, "matched_slot_outcomes": paired}


def outcomes(rows, actions, plans, discovery):
    def by_order(table, field):
        return [
            sum(flag(r, field) for r in table if r["order"] == str(seed))
            for seed in ORDERS
        ]

    def block(group):
        return {
            "rate": mean(flag(r, "confirmed") for r in group),
            "points": round(mean(float(r["points"]) for r in group), 6),
        }

    confirmed = by_order(rows, "confirmed")
    stats = {
        "by_order": confirmed,
        "confirmed": mean(confirmed),
        "supported": mean(by_order(rows, "supported")),
        **block(rows),
        **trial_diagnostics(rows, actions, discovery),
        "applied": sum(flag(r, "applied") for r in actions),
        "selected": sum(flag(r, "selected") for r in actions),
        "rewards": [sum(r["reward"] == s for r in actions) for s in ("1", "0", "-1")],
        "plans_by_order": by_order(plans, "expanded"),
        "extras": sum(r["extra"] != "0" for r in plans) / len(ORDERS),
        "curve": [],
    }
    for key in ("recovered", "displaced", "fixed5", "expanded"):
        stats[key] = mean(by_order(plans, key))
    for end in range(10, 51, 10):
        group = [r for r in rows if end - 10 < int(r["position"]) <= end]
        stats["curve"].append({"end": end, **block(group)})
    for base in ("evidence", "plain"):
        paired = [discovery[r["order"], base, r["position"]] for r in rows]
        delta = [
            flag(a, "confirmed") - flag(b, "confirmed") for a, b in zip(rows, paired)
        ]
        stats[f"vs_{base}"] = [delta.count(x) for x in (1, -1, 0)]
        stats[f"different_vs_{base}"] = sum(
            locked(a) != locked(b) for a, b in zip(rows, paired)
        )
    return stats


def summarize(verify=False):
    discovery = index("discovery", 50)
    decisions = index("decisions", 100, "step")
    proposals = index("plans", PLAN_COUNT)
    pool = list(utility.records("pool"))
    require(
        len(pool) == len({r["id"] for r in pool}) == PLAN_COUNT, "Invalid prompt panel"
    )
    tasks = sorted({r["task"] for r in discovery.values()})
    require(
        len(tasks) == 50 and all(t.startswith("discovery.") for t in tasks),
        "Invalid cohort",
    )
    validation, refits, incumbents = {}, {}, {}
    edits = set()
    summary = {}
    for policy in POLICIES:
        rows, actions, plans = [], [], []
        for seed in ORDERS:
            order = str(seed)
            sequence = tasks.copy()
            random.Random(seed).shuffle(sequence)
            seen = set()
            applications = 0
            for n, task in enumerate(sequence, 1):
                key = (order, policy, str(n))
                row = discovery[key]
                require(row["task"] == task, f"Task order mismatch at {key}")
                history = applications if policy in REFERENCES else 6 * len(seen)
                require(int(row["history_size"]) == history, f"Wrong history at {key}")
                incumbent = row["metric"], row["t2_program"]
                require(
                    incumbents.setdefault(task, incumbent) == incumbent,
                    "Changed incumbent",
                )
                check_measurements(row, validation, refits)
                if verify:
                    verify_refits(row)
                for step in ("6", "8"):
                    event = decisions[(*key, step)]
                    require(event["task"] == task, "Wrong decision task")
                    donor = event["source"].split("/")[0]
                    if donor.startswith("discovery."):
                        require(donor in seen, "Unavailable donor")
                    verify_pair(row, event)
                    verify_choice(event, bool(flag(event, "applied")))
                    applications += flag(event, "applied")
                    actions.append(event)
                seen.add(task)
                edits.update((task, row[f"t{i}_program"]) for i in range(3, 9))
                rows.append(row)
            for n, question in enumerate(pool, 1):
                plan = proposals[order, policy, str(n)]
                check_plan(plan, question)
                verify_choice(plan, plan["extra"] != "0")
                plans.append(plan)
        summary[policy] = outcomes(rows, actions, plans, discovery)

    def covered(r):
        return max(flag(r, f"p{i}") for i in range(1, 6))

    return {
        "orders": list(ORDERS),
        "unique_edits": len(edits),
        "unique_refits": len(refits) * 6,
        "top1": sum(flag(r, "p1") for r in pool),
        "top5": sum(map(covered, pool)),
        "available_recoveries": [
            r["id"] for r in pool if not covered(r) and (flag(r, "m1") or flag(r, "m2"))
        ],
        "policies": summary,
        "sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                ROOT / "discovery.csv",
                ROOT / "decisions.csv",
                ROOT / "plans.csv",
                utility.ROOT / "pool.csv",
            )
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify", action="store_true", help="Rescore using CPU dependencies"
    )
    parser.add_argument(
        "--json", action="store_true", help="Print machine-readable results"
    )
    args = parser.parse_args()
    summary = summarize(args.verify)
    expected = ROOT / "summary.json"
    require(
        summary == json.loads(expected.read_text(encoding="utf-8")),
        "Scorecard changed",
    )
    if args.json:
        print(json.dumps(summary, indent=2, allow_nan=False))
        return
    print("Policy       Confirmed   Rate   Points   Fixed 5   Expanded   Rate by block")
    for name, stats in summary["policies"].items():
        bins = " ".join(f"{b['rate']:4.0%}" for b in stats["curve"])
        print(
            f"{name:12} {stats['confirmed']:4.1f}/50  {stats['rate']:5.1%}"
            f"  {stats['points']:7.3f}  {stats['fixed5']:5.1f}/{PLAN_COUNT}  {stats['expanded']:5.1f}/{PLAN_COUNT}  {bins}"
        )


if __name__ == "__main__":
    main()
