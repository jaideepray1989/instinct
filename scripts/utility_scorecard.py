"""Recompute the ordered utility study. Run with --verify to check paired refits."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from modelgrove.memory.selective import consecutive_misses
from modelgrove.memory.utility_ranker import POLICIES, reward
from scripts.scorecard import PLAN_COUNT, flag, verify_refits

ROOT = Path(__file__).resolve().parents[1] / "results" / "utility"
ORDERS = (4219, 7039, 12721, 19403, 26003)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def records(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8", newline="") as handle:
        yield from csv.DictReader(handle)


def index(name, dimensions):
    data = {}
    for row in records(name):
        key = tuple(row[k] for k in dimensions)
        require(key not in data, f"Duplicate {key}")
        data[key] = row
    return data


def verify_pair(row, decision):
    """Check the trigger and credit against the entering validation leader."""
    step = int(decision["step"])
    direction = 1 if row["metric"] == "ndcg@10" else -1

    def scores(i):
        return [float(row[f"t{i}_val{seed}"]) for seed in (1, 2)]

    def best(through):
        return max(range(2, through + 1), key=lambda j: direction * mean(scores(j)))

    def margin(i):
        return 0.005 if direction == 1 else max(1e-9, 0.03 * abs(mean(scores(i))))

    before = best(step - 4)
    leader = best(step - 2)
    gain = direction * (mean(scores(leader)) - mean(scores(before)))
    require(
        flag(decision, "stalled") == int(gain + 1e-12 < margin(before)),
        "Wrong plateau trigger",
    )
    used = flag(decision, "applied")
    require(
        used <= flag(decision, "stalled") and used == bool(decision["source"]),
        "Invalid attribution",
    )
    require(
        flag(decision, "selected") == int(used and int(row["pick"]) == step),
        "Wrong selection",
    )
    if used:
        change = [direction * (x - y) for x, y in zip(scores(step), scores(leader))]
        require(
            int(decision["reward"]) == reward(change, margin(leader)),
            "Wrong validation reward",
        )
    else:
        require(not decision["reward"], "Reward without use")


def summarize(verify=False):
    ds = index("discovery", ("order", "policy", "position"))
    dr = index("decisions", ("order", "policy", "position", "step"))
    ps = index("plans", ("order", "policy", "position"))
    pool = list(records("pool"))
    require(
        len(pool) == len({row["id"] for row in pool}) == PLAN_COUNT,
        "Invalid proposal panel",
    )
    require(
        (len(ds), len(dr), len(ps))
        == (1500, 3000, PLAN_COUNT * len(ORDERS) * len(POLICIES)),
        "Incorrect study size",
    )
    summary = {}
    unique = set()
    refits = set()
    first = sum(flag(row, "p1") for row in pool)

    def original(row):
        return max(flag(row, f"p{i}") for i in range(1, 6))

    covered = sum(map(original, pool))
    possible = [
        row["id"]
        for row in pool
        if not original(row) and (flag(row, "m1") or flag(row, "m2"))
    ]
    taskset = {r["task"] for r in ds.values()}
    require(len(taskset) == 50, "Different Discovery cohorts")
    for policy in POLICIES:
        discovery = []
        actions = []
        plans = []
        by_order = []
        for seed in ORDERS:
            order = str(seed)
            current = []
            released = 0
            seen = set()
            for n in range(1, 51):
                key = (order, policy, str(n))
                row = ds[key]
                task = row["task"]
                require(
                    row["edits"] == "6" and row["invalid"] == "0",
                    "Incomplete edit budget",
                )
                require(
                    task not in seen and task == ds[order, "plain", str(n)]["task"],
                    "Task order mismatch",
                )
                require(released == int(row["history_size"]), "Time boundary violation")
                if verify:
                    verify_refits(row)
                for step in ("6", "8"):
                    event = dr[(*key, step)]
                    require(event["task"] == task, "Incorrect task attribution")
                    ref = event["source"]
                    if ref.startswith("discovery."):
                        require(ref.split("/")[0] in seen, "Unavailable donor")
                    verify_pair(row, event)
                    released += flag(event, "applied")
                    actions.append(event)
                seen.add(task)
                unique.update((task, row[f"t{j}_program"]) for j in range(3, 9))
                refits.update((task, row[f"t{j}_program"]) for j in ("2", row["pick"]))
                current.append(row)
            discovery.extend(current)
            by_order.append(sum(flag(row, "confirmed") for row in current))
            prior = defaultdict(list)
            for n, question in enumerate(pool, 1):
                row = ps[order, policy, str(n)]
                family = question["family"]
                require(
                    (row["family"], row["id"]) == (family, question["id"]),
                    "Unexpected prompt",
                )
                # A filtered family has gaps in its history. Keep its observed
                # routing decisions and check consistency across orders and arms.
                reviewed = bool(flag(question, "recorded_review"))
                if family != "slm":
                    require(
                        reviewed == (consecutive_misses(prior[family]) >= 2),
                        "Review differs from consecutive misses",
                    )
                trigger = policy != "plain" and reviewed
                extra = int(row["extra"])
                require(
                    trigger == flag(row, "trigger")
                    and extra in (0, 1, 2)
                    and (not extra or trigger),
                    "Bad routing",
                )
                hit = flag(question, "m" + str(extra)) if extra else 0
                missing = flag(question, "unknown" + str(extra)) if extra else 0
                base = original(question)
                require(
                    [
                        flag(row, k)
                        for k in (
                            "top1",
                            "top5",
                            "extra_hit",
                            "unmatched",
                            "expanded",
                            "recovered",
                        )
                    ]
                    == [
                        flag(question, "p1"),
                        base,
                        hit,
                        missing,
                        max(base, hit),
                        hit * (1 - base),
                    ],
                    "Inconsistent matching",
                )
                prior[family].append(bool(flag(question, "p1")))
                plans.append(row)
        changes = 0
        differences = []
        for r in discovery:
            other = ds[r["order"], "evidence", r["position"]]
            changes += (
                r["t" + r["pick"] + "_program"]
                != other["t" + other["pick"] + "_program"]
            )
            differences.append(flag(r, "confirmed") - flag(other, "confirmed"))
        curve = []
        for start in range(1, 51, 10):
            block = [r for r in discovery if start <= int(r["position"]) < start + 10]
            curve.append(
                {
                    "end": start + 9,
                    "rate": mean(flag(r, "confirmed") for r in block),
                    "points": round(mean(float(r["points"]) for r in block), 6),
                }
            )
        summary[policy] = {
            "by_order": by_order,
            "confirmed": mean(by_order),
            "supported": sum(flag(r, "supported") for r in discovery) / 5,
            "points": round(mean(float(r["points"]) for r in discovery), 6),
            "vs_gate": [differences.count(x) for x in [1, -1, 0]],
            "different_selections": changes,
            "applied": sum(flag(r, "applied") for r in actions),
            "multiple_options": sum(int(r["eligible"]) >= 2 for r in actions),
            "reranked": sum(flag(r, "reranked") for r in actions),
            "rewards": [
                sum(r["reward"] == s for r in actions) for s in ["1", "0", "-1"]
            ],
            "plans_by_order": [
                sum(flag(r, "expanded") for r in plans if int(r["order"]) == s)
                for s in ORDERS
            ],
            "reviewed": sum(flag(r, "trigger") for r in plans) / 5,
            "extras": sum(r["extra"] != "0" for r in plans) / 5,
            "recovered": sum(flag(r, "recovered") for r in plans) / 5,
            "unmatched": sum(flag(r, "unmatched") for r in plans) / 5,
            "curve": curve,
        }
    return {
        "orders": list(ORDERS),
        "unique_edits": len(unique),
        "unique_refits": len(refits) * 6,
        "top1": first,
        "top5": covered,
        "available_recoveries": possible,
        "policies": summary,
        "sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                ROOT / (name + ".csv")
                for name in ("discovery", "decisions", "plans", "pool")
            )
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Recompute the paired hidden scores using the CPU dependencies",
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    summary = summarize(args.verify)
    require(
        summary == json.loads((ROOT / "summary.json").read_text(encoding="utf-8")),
        "Scorecard changed",
    )
    if args.json:
        print(json.dumps(summary, indent=2))
        return
    print("Policy      Confirmed   Points   Plans    Confirmation rate by block")
    for name, stats in summary["policies"].items():
        bins = " ".join(f"{b['rate']:5.0%}" for b in stats["curve"])
        print(
            f"{name:11} {stats['confirmed']:5.1f}/50   {stats['points']:6.3f}  {mean(stats['plans_by_order']):4}/{PLAN_COUNT}   {bins}"
        )


if __name__ == "__main__":
    main()
