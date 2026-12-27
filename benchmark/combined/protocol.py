"""Bind local development history to feasible architecture edits and analogies."""

import json
from functools import lru_cache
from pathlib import Path

from benchmark.autoresearch import engine, plateau, study
from benchmark.paper_memory import experiment, retrieval
from modelgrove import reflect

from .history import records

ROOT = Path(__file__).resolve().parent
PLAN = json.loads((ROOT / "plan.json").read_text())

# Family-level hypotheses, independent of task IDs, outcomes and trial order.
# Target axis, target setting, arXiv ID, donor axis, analogous donor destination(s).
# The source is motivation, not evidence for the exact proposed implementation.
LINKS = {
    "slm": [
        ("mixer", "gru", "1412.3555", "mixer", "gru"),
        ("mixer", "attention", "1706.03762", "mixer", "attention"),
        ("mixer", "conv3", "1705.03122", "mixer", "conv"),
        ("mixer", "dilated", "1803.01271", "mixer", "conv"),
        ("position", "learned", "2104.09864", "position", "learned"),
        ("readout", "query", "1706.03762", "readout", "gated"),
        ("position", "none", "2104.09864", "position", "none"),
    ],
    "gr": [
        ("summary", "attention", "1808.09781", "history", "attention"),
        ("summary", "recent", "1809.07426", "history", "last,last-three"),
        ("slots", "local", "2305.05065", "slot", "local"),
        ("slots", "shared", "2305.05065", "slot", "shared"),
    ],
    "dnn": [
        ("interaction", "cross", "1703.04247", "features", "products,outer"),
        ("interaction", "gate", "1905.09433", "features", "routed"),
        ("interaction", "plain", "2008.13535", "features", "raw"),
        ("features", "gaps", "1810.11921", "features", "gaps,price-gap"),
        ("features", "relative", "1810.11921", "features", "relative"),
        ("features", "log-count", "1703.04247", "features", "log"),
    ],
    "sets": [
        ("pool", "mean", "1703.06114", "pool", "mean"),
        ("pool", "attention", "1810.00825", "pool", "attention"),
        ("encoder", "stacked", "1612.00593", "projection", "deep"),
        ("encoder", "single", "1612.00593", "projection", "shallow"),
        ("view", "pair-distance", "1706.02413", "relation", "distance"),
        ("view", "center", "1706.02413", "coordinates", "centered"),
    ],
    "tabular": [
        ("block", "bilinear", "1703.04247", "interactions", "bilinear"),
        ("block", "dense", "2106.11959", "interactions", "none"),
        ("block", "gated", "2106.11959", "sharing", "soft-routing"),
    ],
    "temporal": [
        ("kernel", "5", "1803.01271", "kernel", "7"),
        ("kernel", "3", "1803.01271", "kernel", "3"),
        ("readout", "attention", "2211.14730", "pool", "attention"),
        ("readout", "mean", "2211.14730", "pool", "mean"),
        ("view", "standardize", "2201.12740", "scale", "per-channel"),
        ("view", "increments", "2201.12740", "coordinates", "increments"),
        ("view", "spectrum", "2210.02186", "layout", "shared-phase"),
    ],
    "vision": [
        ("spacing", "2", "1511.07122", "dilation", "2"),
        ("spacing", "1", "1511.07122", "dilation", "1"),
        ("reduction", "peak", "1908.07919", "pool", "max"),
        ("reduction", "mean", "1908.07919", "pool", "mean"),
        ("kernel", "3", "1511.07122", "kernel", "3"),
        ("kernel", "5", "1511.07122", "kernel", "5"),
        ("kernel", "1", "1704.04861", "kernel", "1"),
    ],
}


def oriented(row, reverse):
    if not reverse:
        return row
    return {
        **row,
        "before": row["after"],
        "after": row["before"],
        "from_trial": row["to_trial"],
        "to_trial": row["from_trial"],
        "gains": [-v for v in row["gains"]],
        "size_delta": 1 - 1 / (1 - row["size_delta"]),
    }


@lru_cache(maxsize=7)
def _papers(family):
    return {
        r["arxiv"]: f"{family}/{r['arxiv']}v{r['version']}"
        for r in map(json.loads, retrieval.CARDS.read_text().splitlines())
        if r["family"] == family
    }


def actions(task, best):
    source = records(task.family)
    links = LINKS[task.family].copy()
    # Width analogies are directional. Source and target layer dimensions can differ.
    width_papers = {
        "vision": "1602.07360",
        "dnn": "2008.13535",
        "tabular": "2106.11959",
    }
    if task.family in width_papers:
        for v in task.choices["width"]:
            if v != best["width"]:
                trend = "narrower" if int(v) < int(best["width"]) else "wider"
                links.append(("width", v, width_papers[task.family], "width", trend))
    for axis, value, arxiv, donor_axis, targets in links:
        if value not in task.choices.get(axis, ()) or value == best[axis]:
            continue
        cases = []
        for row in source:
            if row["axis"] != donor_axis:
                continue
            if axis == "width":
                reverse = (int(row["after"]) < int(row["before"])) != (
                    targets == "narrower"
                )
            else:
                group = targets.split(",")
                if (row["before"] in group) == (row["after"] in group):
                    continue
                reverse = row["before"] in group
            cases.append(oriented(row, reverse))
        yield {
            "axis": axis,
            "value": value,
            "paper": _papers(task.family)[arxiv],
            "analogy": f"{donor_axis}→{targets}",
            "contrasts": cases,
        }


def scope(task, history):
    if task.suite != "plateau" or len(history) not in PLAN["combined_reviews_after"]:
        raise ValueError(
            "Review only the four-trial start or the seven-trial follow-up"
        )
    # Whitelist the feedback fields. No hidden refits or future trials enter retrieval.
    trials = [
        {
            "config": r["candidate"]["config"],
            "score": r["validation"]["score"],
            "elements": sum(r["validation"][k] for k in ("parameters", "buffers")),
            "eligible": r["eligible"],
        }
        for r in history
    ]
    best = study.best_trial(task, history)["trial"]
    return {
        "choices": task.choices,
        "trials": trials,
        "track": task.track,
        "incumbent": best,
        "actions": list(actions(task, trials[best - 1]["config"])),
    }


def review(task, history, decision=None):
    return reflect(
        f"{task.title} {task.problem} {' '.join(task.choices)}",
        mode="combined",
        graph=retrieval.path(task.family),
        dataset=task.id,
        model=task.family,
        metric=task.metric,
        direction="min" if task.metric in ("nll", "rmse") else "max",
        scope=scope(task, history),
        k=PLAN["top_k"],
        decision=decision,
    )


def attribution(task, proposal, history):
    info = review(task, history)
    tags = {f"p{i}": r["id"] for i, r in enumerate(info["candidates"], 1)}
    choice = None if proposal["tag"] == "-" else tags[proposal["tag"]]
    decision = {
        "packet_id": info["packet_id"],
        "choice": choice,
        "why": proposal["why"],
        "check": proposal["check"],
    }
    return review(task, history, decision)["decision"]


def advice(task, history):
    info = review(task, history)
    progress = info["progress"]
    recent = [m for m in progress["misses"] if m["trial"] >= 3]
    best = progress["incumbent"]
    failures = [m["trial"] for m in recent if not m["eligible"]]
    line = f"Control T{best}. "
    if failures:
        line += f"Quality gate failed on {failures}. Do not trade accuracy for size beyond tolerance."
    else:
        near = max(
            recent,
            key=lambda r: (
                r["elements_saved"] if task.track == "perf" else r["quality_delta"]
            ),
        )
        delta = f"{near['quality_delta']:+.4g}"
        n = len(near["changed"])
        line += f"T{near['trial']} vs control: quality gain {delta}, {near['elements_saved']:+} elements saved. "
        line += (
            f"{n} settings differed. Isolate one."
            if n > 1
            else "Single-setting contrast."
        )
    details = {}
    for i, c in enumerate(info["candidates"], 1):
        d = c["donors"]
        context = (
            f"Only bundled in T{','.join(map(str, c['bundled']))}."
            if c["bundled"]
            else "Untried level."
        )
        cue = "Caution" if d["negative"] > d["positive"] else "Probe"
        details[f"p{i}"] = (
            f"{c['paper']} {cue} for {c['axis']}={c['value']} alone vs T{best}. {context} "
            f"Analog {c['analogy']} across tasks (+/−/mixed): {d['positive']}/{d['negative']}/{d['mixed']}. "
            f"{c['guidance']} Limit: {c['evidence'][0]['limit']}"
        )
    return line, details


def _annotate(task, rows, description, rule):
    line, details = advice(task, rows)
    rule["tags"] = list(details)
    return "\n".join(
        [description, line, *[f"{tag} {value}" for tag, value in details.items()]]
    )


def packet(seed):
    text, rules = experiment.packet(seed, "plain")
    blocks = text.strip().split("\n\n")
    for i, key in enumerate(experiment.order(seed)):
        task = engine.TASKS[key]
        blocks[i] = _annotate(task, plateau.record(task)["trials"], blocks[i], rules[i])
    return "\n\n".join(blocks) + "\n", rules


def feedback(runs):
    lines = experiment.feedback(runs).splitlines()
    lines[0] += (
        " Refreshed tags below replace earlier p1/p2 for the final proposal. Analog counts describe other tasks only."
    )
    rules = []
    for i, run in enumerate(runs, 1):
        t = engine.TASKS[run["task"]]
        rows = run["trials"]
        rule = {
            "shape": [len(v) for v in t.choices.values()],
            "used": [experiment.code(t, r["candidate"]["config"]) for r in rows[:4]],
        }
        lines[i] = _annotate(t, rows, lines[i], rule)
        rules.append(rule)
    return "\n".join(lines) + "\n", rules
