"""Verify the paired comparisons and print per-architecture differences without ML dependencies."""

import csv
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
FAMILIES = ("dnn", "gr")


def read(name):
    with (HERE / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, strict=True))


def audit_experiments():
    """Validate pairing, unique edits, finalist IDs, source IDs and private scores."""
    paired = {(r["task"], r["draw"]): r for r in read("paired")}
    observed = defaultdict(dict)
    finalists = {}
    for entry in read("experiments"):
        key = entry["task"], entry["draw"], entry["arm"]
        edit = int(entry["edit"])
        if edit in observed[key]:
            raise ValueError(f"Repeated experiment {key} {edit}")
        observed[key][edit] = entry["program"]
        vals = [float(entry[f"seed_{letter}"]) for letter in "ab"]
        if not isclose(mean(vals), float(entry["score"]), abs_tol=1e-12):
            raise ValueError(f"Incorrect validation score for {key}")
        if int(entry["selected"]):
            if key in finalists:
                raise ValueError(f"Multiple selections on {key}")
            finalists[key] = edit
    scores = read("validation")
    controls = {(t, d, a) for t, d in paired for a in "NMR"}
    if len(scores) != 126 or set(observed) != controls:
        raise ValueError("Unexpected experiment panel")
    for row in scores:
        key = t, d, a = row["task"], row["draw"], row["arm"]
        controls.remove(key)
        if set(observed[key]) != set(range(1, 7)):
            raise ValueError(f"Incomplete training history for {key}")
        if any(observed[key][i] != observed[t, d, "N"][i] for i in range(1, 6)):
            raise ValueError(f"Unmatched early programs on {key}")
        if (
            int(row["selected"]) != finalists.get(key, 0)
            or row["selected"] != paired[t, d][a + "_edit"]
            or row["points"] != paired[t, d][a]
            or row["confirmed"] != paired[t, d][a + "_confirmed"]
        ):
            raise ValueError(f"Incorrect finalist on {key}")
    outcomes = read("mechanisms")
    if len(outcomes) != 42 or {(r["task"], r["draw"]) for r in outcomes} != set(paired):
        raise ValueError("Incorrect mechanism panel")
    for r in outcomes:
        row = paired[r["task"], r["draw"]]
        if (
            r["record"]
            and (
                r["record"] not in r["retained"].split()
                or r["record"] not in r["retrieved"].split()
            )
            or r["record_won"] != row["R_new6"]
            or r["points"] != row["R"]
        ):
            raise ValueError("Inconsistent record-use trace")

    verify_templates(paired, observed)


def verify_templates(paired, observed):
    """Check the admitted template hashes and trace each replacement."""
    menus = read("menus")
    if len(menus) != 42 or {(m["task"], m["draw"]) for m in menus} != set(paired):
        raise ValueError("Unexpected template comparison panel")
    for m in menus:
        task, draw = m["task"], m["draw"]
        row = paired[task, draw]
        for a in "MR":
            replacement = row[a + "_replaced"] == "1"
            name = m[a + "_edit6"]
            if replacement:
                mode = name.rsplit(".", 1)[-1]
                if (
                    mode not in ("direct", "residual")
                    or m[mode] != observed[task, draw, a][6]
                ):
                    raise ValueError(
                        "A replacement did not match the approved template"
                    )
            elif name != "backup":
                raise ValueError("An unchanged edit did not use the backup")
        same_code = observed[task, draw, "M"][6] == observed[task, draw, "R"][6]
        if (
            same_code != bool(int(m["same_edit6"]))
            or (same_code and not int(m["same_finalist"]))
            or (int(m["same_finalist"]) and float(row["R_minus_M"]) != 0)
        ):
            raise ValueError("Inconsistent paired outcomes")
    funnel = read("funnel")
    if len(funnel) != 9 or {(r["group"], r["arm"]) for r in funnel} != {
        (g, a) for a in "NMR" for g in ("all", *FAMILIES)
    }:
        raise ValueError("Incomplete selection counts")
    for group in funnel:
        a = group["arm"]
        sample = [r for r in paired.values() if group["group"] in ("all", r["family"])]
        wins = [r for r in sample if int(r[a + "_new6"])]
        measures = {
            "runs": len(sample),
            "replaced": sum(int(r[a + "_replaced"]) for r in sample),
            "validation_winners": len(wins),
            "transferred_winners": sum(int(r[a + "_transfer"]) for r in wins),
            "confirmed_winners": sum(int(r[a + "_confirmed"]) for r in wins),
            "all_confirmed": sum(int(r[a + "_confirmed"]) for r in sample),
        }
        if any(int(group[k]) != v for k, v in measures.items()):
            raise ValueError("Inconsistent selection counts")


def summarize():
    audit_experiments()
    tasks = defaultdict(dict)
    for row in read("paired"):
        task, draw = row["task"], row["draw"]
        if draw in tasks[task] or task.split(".")[1] != row["family"]:
            raise ValueError(f"Invalid task or repeated draw on {task}")
        score = {a: float(row[a]) for a in "NMR"}
        if not all(-100 <= x <= 100 for x in score.values()):
            raise ValueError("Out-of-bounds score")
        for arm in "NM":
            if score["R"] - score[arm] != float(row["R_minus_" + arm]):
                raise ValueError(f"Wrong paired difference on {task}")
        tasks[task][draw] = score
    if len(tasks) != 14 or any(set(v) != {"1", "2", "3"} for v in tasks.values()):
        raise ValueError("Expected three distinct draws on all 14 tasks")
    reported = {r["group"]: r for r in read("families")}
    summary = {}
    for group in (*FAMILIES, "all"):
        families = {"all": FAMILIES}.get(group, (group,))
        sample = [v for k, v in tasks.items() if k.split(".")[1] in families]
        if len(sample) != 7 * len(families):
            raise ValueError(f"Unexpected task count for {group}")
        values = {
            a: mean(mean(x[a] for x in v.values()) for v in sample) for a in "NMR"
        }
        for arm in "NM":
            changes = [mean(x["R"] - x[arm] for x in v.values()) for v in sample]
            values["R_minus_" + arm] = mean(changes)
            counts = (
                sum(d > 0 for d in changes),
                changes.count(0),
                sum(d < 0 for d in changes),
            )
            reference = tuple(
                int(reported[group][f"vs_{arm}_{k}"])
                for k in ("wins", "ties", "losses")
            )
            if counts != reference:
                raise ValueError(f"Incorrect task outcomes for {group} vs {arm}")
        if not all(
            isclose(val, float(reported[group][k]), abs_tol=1e-12)
            for k, val in values.items()
        ):
            raise ValueError(f"Incorrect mean for {group}")
        summary[group] = values
    return summary


if __name__ == "__main__":
    print("Group        Matched  Current Template     R − N    R − M")
    for name, values in summarize().items():
        scores = " ".join(f"{values[k]:8.3f}" for k in "NMR")
        changes = " ".join(f"{values['R_minus_' + k]:+8.3f}" for k in "NM")
        print(f"{name:11} {scores} {changes}")
