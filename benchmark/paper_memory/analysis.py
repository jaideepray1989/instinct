"""Paired summaries. Search repeats share a workload, so resample whole tasks."""

from collections import Counter, defaultdict
from statistics import mean

import numpy as np

from benchmark.autoresearch import compare, engine, scoring, study

from .evaluate import PACKS, require
from .experiment import code
from .retrieval import PLAN


def paired_interval(rows):
    by_task = defaultdict(list)
    for key, delta in rows:
        by_task[key].append(delta)
    x = np.array([mean(by_task[k]) for k in sorted(by_task)])
    rng = np.random.default_rng(PLAN["bootstrap_seed"])
    boot = rng.choice(x, size=(PLAN["bootstrap_draws"], len(x))).mean(1)
    return [float(y) for y in np.percentile(boot, [2.5, 97.5])]


def progress(run, index):
    t = engine.TASKS[run["task"]]
    rows = run["trials"]
    prior = study.best_trial(t, rows[:4])["validation"]
    v = study.best_trial(t, rows[:index])["validation"]
    size = prior["parameters"] + prior["buffers"]
    threshold = scoring.minimum(t, prior["score"], size, size)
    return (engine.compare(t, prior, v)["gain"] or 0) >= threshold


def selection(item):
    run = item["run"]
    chosen = run["lock"]["selected"]
    task = engine.TASKS[run["task"]]
    choices = [d["choice"] if d else None for d in item["decisions"]]
    return {
        "opening": sorted(item["batch"]["codes"]),
        "chosen": code(task, run["trials"][chosen - 1]["candidate"]["config"]),
        "trial": chosen,
        "attributed": choices,
        "attributed_selection": choices[int(chosen == 8)] if chosen > 4 else None,
        "val_5": progress(run, 5),
        "val_7": progress(run, 7),
        "val_8": progress(run, 8),
    }


def pairs(records):
    group = {}
    for item, primary, replication in records:
        key = (item["run"]["task"], item["order_seed"])
        row = group.setdefault(key, {"task": key[0], "seed": key[1]})
        arm = item["arm"]
        require(arm not in row, key)
        row[arm] = {
            "selection": selection(item),
            "pack1": primary,
            "pack2": replication,
        }
    for row in group.values():
        for pack in PACKS:
            row[pack] = compare.pair(row["reflect"][pack], row["plain"][pack])
    return list(group.values())


def score(rows):
    report = {"pairs": len(rows)}
    for arm in PLAN["arms"]:
        edits = [r[arm]["selection"] for r in rows]
        report[arm] = {
            "validation": {
                str(i): sum(p[f"val_{i}"] for p in edits) for i in (5, 7, 8)
            },
            "confirmed_both": sum(
                all(r[arm][p]["plateau"]["confirmed"] for p in PACKS) for r in rows
            ),
            "supported_both": sum(
                all(r[arm][p]["plateau"]["supported"] for p in PACKS) for r in rows
            ),
            "attributed_sessions": sum(any(p["attributed"]) for p in edits),
            "attributed_selections": sum(
                bool(p["attributed_selection"]) for p in edits
            ),
        }
    report["different_choices"] = sum(
        r["plain"]["selection"]["chosen"] != r["reflect"]["selection"]["chosen"]
        for r in rows
    )
    for pack in PACKS:
        comparisons = [r[pack] for r in rows]
        report[pack] = {
            arm: {
                k: sum(r[arm][pack]["assessment"][k] for r in rows)
                for k in ("confirmed", "supported", "eligible")
            }
            for arm in PLAN["arms"]
        }
        report[pack].update(
            {
                "reflect_only": sum(
                    c["left_break"] and not c["right_break"] for c in comparisons
                ),
                "plain_only": sum(
                    c["right_break"] and not c["left_break"] for c in comparisons
                ),
                "both": sum(c["right_break"] and c["left_break"] for c in comparisons),
                "neither": sum(
                    not c["right_break"] and not c["left_break"] for c in comparisons
                ),
                "reflect_wins": sum(c["winner"] == "left" for c in comparisons),
                "plain_wins": sum(c["winner"] == "right" for c in comparisons),
                "ties": sum(c["winner"] == "tie" for c in comparisons),
            }
        )
    return report


def summarize(rows):
    out = score(rows)
    out["different_openings"] = sum(
        r["plain"]["selection"]["opening"] != r["reflect"]["selection"]["opening"]
        for r in rows
    )
    chosen = defaultdict(set)
    for r in rows:
        chosen[r["task"]].update(r[a]["selection"]["chosen"] for a in PLAN["arms"])
    out["unanimous_tasks"] = sum(len(opts) == 1 for opts in chosen.values())
    out["distinct_locked_architectures"] = sum(map(len, chosen.values()))
    out["by_order"] = {
        str(seed): score([r for r in rows if r["seed"] == seed])
        for seed in PLAN["order_seeds"]
    }
    for attribute in ("track", "family"):
        values = {getattr(engine.TASKS[r["task"]], attribute) for r in rows}
        out["by_" + attribute] = {
            v: score(
                [r for r in rows if getattr(engine.TASKS[r["task"]], attribute) == v]
            )
            for v in sorted(values)
        }
    for p in PACKS:
        contrasts = [
            (r["task"], int(r[p]["left_break"]) - int(r[p]["right_break"]))
            for r in rows
        ]
        out[p]["delta"] = mean(v for k, v in contrasts)
        out[p]["paired_task_interval"] = paired_interval(contrasts)
    out["attributions"] = dict(
        Counter(
            tag for r in rows for tag in r["reflect"]["selection"]["attributed"] if tag
        )
    )
    return out
