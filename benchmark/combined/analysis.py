"""Paired evaluation of Combined Reflection against two frozen Astra High controls."""

from collections import Counter
from itertools import product
from statistics import mean

from benchmark.autoresearch import compare, engine
from benchmark.paper_memory.analysis import paired_interval, selection
from benchmark.paper_memory.evaluate import PACKS, require

from .protocol import PLAN, review

CONTROLS = ("plain", "reflect")
ARMS = (*CONTROLS, "combined")
NAMES = {"plain": "Plain", "reflect": "Literature", "combined": "Combined"}


def _alignment(item):
    """Compare actual architectures with the exact single-axis probes shown."""
    run = item["run"]
    task = engine.TASKS[run["task"]]
    trials = run["trials"]
    configs = [r["candidate"]["config"] for r in trials]
    chosen = run["lock"]["selected"]
    result = {}
    displayed = []
    for label, start, stop, decision in zip(
        ("batch", "last"), (4, 7), (7, 8), item["decisions"], strict=True
    ):
        info = review(task, trials[:start])
        baseline = configs[info["progress"]["incumbent"] - 1]
        probes = {
            c["id"]: {**baseline, c["axis"]: c["value"]} for c in info["candidates"]
        }
        displayed.append(list(probes))
        tested = {key for key, cfg in probes.items() if cfg in configs[start:stop]}
        result[label] = {
            "offered": bool(probes),
            "tested": bool(tested),
            "cited_and_tested": decision["choice"] in tested,
            "locked": start < chosen <= stop and configs[chosen - 1] in probes.values(),
        }
    result["changed"] = displayed[0] != displayed[1]
    return result


def _matched(records):
    """Pair by workload and order, independently of file order."""
    cases = sorted(t.id for t in engine.TASKS.values() if t.suite == PLAN["suite"])
    keys = list(product(cases, PLAN["order_seeds"]))
    matches = {key: {} for key in keys}
    packs = {p: set() for p in PACKS}
    for item, first, second in records:
        key = (item["run"]["task"], item["order_seed"])
        arm = item["arm"]
        require(key in matches and arm in ARMS and arm not in matches[key], (key, arm))
        row = {"selection": selection(item)}
        if arm == "combined":
            row["alignment"] = _alignment(item)
        for p, result in zip(PACKS, (first, second), strict=True):
            require(result["task"] == key[0] and result["pack"], (key, p))
            packs[p].add(result["pack"])
            row[p] = result
        matches[key][arm] = row
    require(all(len(ids) == 1 for ids in packs.values()), "mixed test packs")
    require(packs["pack1"].isdisjoint(packs["pack2"]), "reused test pack")
    for (task_id, seed), row in matches.items():
        require(len(row) == len(ARMS), (task_id, seed))
        task = engine.TASKS[task_id]
        row.update(task=task_id, family=task.family, track=task.track, order=seed)
    return list(matches.values())


def _arm(rows, arm):
    stats = {}
    selections = [row[arm]["selection"] for row in rows]
    for pack in PACKS:
        stats[pack] = {
            key: sum(r[arm][pack]["assessment"][key] for r in rows)
            for key in ("confirmed", "supported", "eligible")
        }
    for key in ("confirmed", "supported"):
        stats[key + "_both"] = sum(
            all(r[arm][p]["assessment"][key] for p in PACKS) for r in rows
        )
    stats["validation"] = {
        str(step): sum(s[f"val_{step}"] for s in selections) for step in (5, 7, 8)
    }
    stats["attributed_sessions"] = sum(any(s["attributed"]) for s in selections)
    stats["attributed_selections"] = sum(
        bool(s["attributed_selection"]) for s in selections
    )
    return stats


def _compare(rows, control, intervals):
    stats = {}
    for field, key in (
        ("opening", "different_openings"),
        ("chosen", "different_choices"),
    ):
        stats[key] = sum(
            r["combined"]["selection"][field] != r[control]["selection"][field]
            for r in rows
        )
    for pack in PACKS:
        comparisons = [
            compare.pair(r["combined"][pack], r[control][pack]) for r in rows
        ]
        winners = Counter(c["winner"] for c in comparisons)
        events = Counter((c["left_break"], c["right_break"]) for c in comparisons)
        changes = [
            (c["task"], int(c["left_break"]) - int(c["right_break"]))
            for c in comparisons
        ]
        stats[pack] = {
            "combined_only": events[True, False],
            "control_only": events[False, True],
            "both": events[True, True],
            "neither": events[False, False],
            "wins": winners["left"],
            "ties": winners["tie"],
            "losses": winners["right"],
            "delta": mean(d for _, d in changes),
        }
        if intervals:
            stats[pack]["paired_task_interval"] = paired_interval(changes)
    return stats


def _stats(rows, intervals=False):
    return {
        "pairs": len(rows),
        "arms": {arm: _arm(rows, arm) for arm in ARMS},
        "comparisons": {c: _compare(rows, c, intervals) for c in CONTROLS},
    }


def _summary(rows):
    out = _stats(rows, intervals=True)
    for group in ("order", "track", "family"):
        out["by_" + group] = {
            str(k): _stats([r for r in rows if r[group] == k])
            for k in sorted({r[group] for r in rows})
        }
    for arm in ARMS:
        out["arms"][arm]["citations"] = dict(
            Counter(
                tag for r in rows for tag in r[arm]["selection"]["attributed"] if tag
            )
        )
    usage = [row["combined"]["alignment"] for row in rows]
    out["alignment"] = {
        stage: {key: sum(r[stage][key] for r in usage) for key in usage[0][stage]}
        for stage in ("batch", "last")
    }
    out["alignment"]["changed"] = sum(r["changed"] for r in usage)
    return out


def summarize(records):
    """Report counts and paired differences on a fraction scale."""
    return _summary(_matched(records))


def _group_line(label, data):
    cells = [str(data["arms"][a]["pack1"]["confirmed"]) for a in ARMS]
    cells += [
        f"{100 * data['comparisons'][c]['pack1']['delta']:+.1f}" for c in CONTROLS
    ]
    return f"| {label} | {data['pairs']} | " + " | ".join(cells) + " |"


def scorecard(records, summary=None):
    """Render the matched scorecard from the same checked records as the JSON."""
    rows = _matched(records)
    data = _summary(rows) if summary is None else summary
    n = data["pairs"]
    arms, comparisons = data["arms"], data["comparisons"]
    lines = [
        "# Astra High with Combined Reflection",
        "",
        "[Study design](README.md) · [Full statistics](results/summary.json) · [Break criteria](../autoresearch/SCORING.md)",
        "",
        "The primary comparison is Combined minus plain Astra High on the first pack. Literature uses paper retrieval alone and serves as a second control. Each arm covers the same 30 stalled architecture searches in three orders. All submitted searches count, including those without a citation.",
        "",
        "| Outcome | Plain | Literature | Combined |",
        "|---|---:|---:|---:|",
    ]

    def rate(label, counts):
        lines.append(
            f"| {label} | "
            + " | ".join(f"{x}/{n} ({x / n:.1%})" for x in counts)
            + " |"
        )

    for pack, name in zip(PACKS, ("Primary", "Replication"), strict=True):
        rate(name + " confirmed", [arms[a][pack]["confirmed"] for a in ARMS])
    rate("Confirmed on both packs", [arms[a]["confirmed_both"] for a in ARMS])
    rate("Interval support on both packs", [arms[a]["supported_both"] for a in ARMS])
    for step in ("5", "7", "8"):
        rate(
            "Validation threshold by trial " + step,
            [arms[a]["validation"][step] for a in ARMS],
        )
    lines.extend(
        [
            "",
            "The evaluator rescored the frozen choices from six [previous control sessions](../paper_memory/README.md) alongside three new Combined sessions. Both packs evaluate the same locks. Confirmation requires practical validation and held-out gains. Interval support adds the paired refit uncertainty criterion.",
            "",
            "## Paired outcomes",
            "",
            "Differences are percentage points in confirmed break rate. Positive values favor Combined. The four counts partition the pairs by whether each arm broke the plateau.",
            "",
            "| Control | Pack | Combined only | Control only | Both | Neither | Difference | 95% interval |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for c in CONTROLS:
        for p in PACKS:
            s = comparisons[c][p]
            lo, hi = s["paired_task_interval"]
            lines.append(
                f"| {NAMES[c]} | {p} | {s['combined_only']} | {s['control_only']} | {s['both']} | {s['neither']} | {100 * s['delta']:+.1f} | [{100 * lo:+.1f}, {100 * hi:+.1f}] |"
            )
    lines.extend(
        [
            "",
            "Each interval averages the three differences per task, then resamples whole tasks 20,000 times with replacement (seed 80193). Related tasks share sources and each researcher context spans 30 tasks. The intervals describe these nine contexts. They omit variation from new researchers and repeated evaluation on new workloads.",
            "",
            "The next table compares the held-out objective directly, even for gains below the break threshold. An eligible result beats a failed gate. Two failed gates or objective differences within 1e-9 tie. Opening batches ignore proposal order.",
            "",
            "| Control | Different opening batches | Different locks | Pack | Combined wins | Ties | Control wins |",
            "|---|---:|---:|---|---:|---:|---:|",
        ]
    )
    for c in CONTROLS:
        s = comparisons[c]
        for p in PACKS:
            lines.append(
                f"| {NAMES[c]} | {s['different_openings']}/{n} | {s['different_choices']}/{n} | {p} | {s[p]['wins']} | {s[p]['ties']} | {s[p]['losses']} |"
            )
    lines.extend(
        [
            "",
            "## Evidence use",
            "",
            "Citations are self-reported. A citation on the first batch applies to all three proposals. A cited submission producing a locked model does not establish that the evidence caused the choice.",
            "",
            "| Arm | Continuations with a citation | Cited submissions | Locks from cited submissions |",
            "|---|---:|---:|---:|",
        ]
    )
    for a in ("reflect", "combined"):
        s = arms[a]
        lines.append(
            f"| {NAMES[a]} | {s['attributed_sessions']}/{n} | {sum(s['citations'].values())}/{2 * n} | {s['attributed_selections']}/{n} |"
        )
    lines.extend(
        [
            "",
            "### Did Combined test the suggested architecture?",
            "",
            f"The ranked list of paper and setting IDs changed after feedback in {data['alignment']['changed']}/{n} continuations. An exact test changes only the suggested axis of that round’s incumbent. A lock counts only if the exact test was submitted in that round and won validation. Researchers could also adapt a suggestion or try an unrelated edit.",
            "",
            "| Round | Received a suggestion | Tested any exactly | Tested the cited suggestion exactly | Locked an exact test |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for stage, name in (("batch", "Trials 5–7"), ("last", "Trial 8")):
        values = data["alignment"][stage]
        cells = [
            f"{values[k]}/{n}"
            for k in ("offered", "tested", "cited_and_tested", "locked")
        ]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "## Primary results by group",
            "",
            "The first three arm columns give confirmed counts. The final columns give Combined minus each control in percentage points. Each grouping partitions the same pairs.",
            "",
            "| Group | Pairs | Plain | Literature | Combined | vs plain | vs literature |",
            "|---|---:|---:|---:|---:|---:|---:|",
            _group_line("All", data),
        ]
    )
    for group in ("order", "track", "family"):
        for label, subset in data["by_" + group].items():
            lines.append(_group_line(f"{group} · {label}", subset))
    lines.extend(
        [
            "",
            "## Results by architecture task",
            "",
            "Each cell gives the number of primary breaks and the number that also replicated, out of three orders.",
            "",
            "| Task | Plain | Literature | Combined |",
            "|---|---:|---:|---:|",
        ]
    )
    for key in sorted({r["task"] for r in rows}):
        task = engine.TASKS[key]
        group = [r for r in rows if r["task"] == key]
        counts = [_arm(group, a) for a in ARMS]
        href = f"../autoresearch/{task.suite}/{task.track}/{task.family}/{task.slug}.md"
        cells = [f"{s['pack1']['confirmed']} · {s['confirmed_both']}" for s in counts]
        lines.append(f"| [`{key}`]({href}) | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
