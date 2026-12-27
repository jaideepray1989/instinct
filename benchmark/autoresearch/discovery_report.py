"""Recompute paired Discovery calibration from recorded measurements without executing submissions."""

import json
import math
from statistics import mean, median

from . import challenge, engine, incumbents, scoring, study
from .discovery_replay import ARMS, RESULTS, edits, read, receipts
from .report import FAMILIES, METRICS, require


def verified(folder=RESULTS):
    sessions = read(folder / "sessions.jsonl")
    refits = read(folder / "refits.jsonl")
    rc = json.loads((folder / "receipts.json").read_text())
    require(receipts(sessions, rc["packs"]) == rc, "Discovery receipts")
    for index, (key, pair, record) in enumerate(
        zip(incumbents.tasks(), sessions, refits, strict=True), 1
    ):
        t = engine.TASKS[key]
        require(
            record["task"] == key and set(pair) == set(ARMS) == set(record["arms"]), key
        )
        require(
            len(record["original"]) == 2
            and all(
                len(vals) == len(engine.REFITS) and all(map(math.isfinite, vals))
                for vals in record["original"]
            ),
            key,
        )
        observed = {}
        row = {"task": key, "index": index, "family": t.family}
        for arm in ARMS:
            run = pair[arm]
            outcome = record["arms"][arm]
            expected, pick = edits(key, arm)
            require(
                run["task"] == key == outcome["task"]
                and outcome["commitment"] == run["commitment"],
                key,
            )
            require(
                len(run["trials"]) == 4
                and run["lock"]["selected"] == pick == outcome["selected"],
                key,
            )
            require(pick == study.best_trial(t, run["trials"][2:])["trial"], key)
            for trial, (candidate, hypothesis) in zip(
                run["trials"][2:], expected, strict=True
            ):
                require(
                    candidate == trial["candidate"]
                    and trial["hypothesis"] == hypothesis,
                    key,
                )
                v = trial["validation"]
                scores = [f["score"] for f in v["fits"]]
                require(
                    observed.setdefault(("val", study.digest(candidate)), scores)
                    == scores,
                    key,
                )
            packs = outcome["packs"]
            a = challenge.assess(run, packs)
            require(
                a == outcome["assessment"]
                and [p["pack"] for p in packs] == rc["packs"],
                key,
            )
            classic = []
            incumbent_classic = []
            for n, p in enumerate(packs):
                require(
                    observed.setdefault(
                        ("incumbent", n), (p["incumbent"], p["examples"])
                    )
                    == (p["incumbent"], p["examples"]),
                    key,
                )
                token = study.digest(run["trials"][pick - 1]["candidate"])
                require(observed.setdefault((token, n), p["final"]) == p["final"], key)
                v = run["trials"][0]["validation"]
                original = dict(
                    p,
                    baseline=record["original"][n],
                    baseline_size=v["parameters"] + v["buffers"],
                )
                classic.append(scoring.assess(t, run, original)["confirmed"])
                # Change only the opponent, using trial 2 on validation and its
                # paired refits on test. Keep the original margin and win rule.
                with_incumbent = scoring.assess(
                    t,
                    run,
                    original,
                    incumbent=2,
                    scores=p["incumbent"],
                    size=p["incumbent_size"],
                )
                incumbent_classic.append(with_incumbent["confirmed"])
            row[arm] = {
                "classic": all(classic),
                "incumbent_classic_rules": all(incumbent_classic),
                **a,
            }
        yield row


def totals(rows, arm):
    vals = [r[arm] for r in rows]
    return {
        "tasks": len(rows),
        "classic": sum(v["classic"] for v in vals),
        "incumbent_classic_rules": sum(v["incumbent_classic_rules"] for v in vals),
        "validation": sum(
            v["validation"]["delta"] >= v["validation"]["minimum"] - 1e-12 for v in vals
        ),
        "confirmed": sum(v["confirmed"] for v in vals),
        "supported": sum(v["supported"] for v in vals),
        "severe": sum(v["severe"] for v in vals),
        "mean_points": mean(v["points"] for v in vals),
        "median_points": median(v["points"] for v in vals),
        "median_elements_ratio": median(v["elements_ratio"] for v in vals),
        "mean_points_per_edit": mean(v["points_per_edit"] for v in vals),
    }


def summary(rows):
    data = {arm: totals(rows, arm) for arm in ARMS}
    data["by_family"] = {
        f: {a: totals([r for r in rows if r["family"] == f], a) for a in ARMS}
        for f in FAMILIES
    }
    data["incumbents_from_independent_designs"] = sum(
        r["winner"] == "independent" for r in incumbents.panel().values()
    )
    data["expanded_only"] = sum(
        r["expanded"]["confirmed"] and not r["independent"]["confirmed"] for r in rows
    )
    data["independent_only"] = sum(
        r["independent"]["confirmed"] and not r["expanded"]["confirmed"] for r in rows
    )
    return data


def render_index(rows, stats):
    lines = [
        "# Discovery · AutoResearch",
        "",
        "[Run an experiment](../RESEARCH.md#discovery) · [Hard scoring](../SCORING.md#hard-discovery) · [Calibration protocol](../DISCOVERY.md) · [Machine-readable results](../results/discovery-hard/summary.json)",
        "",
        "Design an original PyTorch model that beats a strong incumbent on validation and two held-out workloads. Every task starts with a two-trial history, leaving six architecture edits. Use the exported packet for a blind attempt. These pages contain measured solutions.",
        "",
        "## How difficult is it?",
        "",
        "The same frozen Astra High submissions were evaluated against both the original starter and the new incumbent on identical fresh packs. Each workflow submitted two models per task. These are calibration results for existing designs. A participant who sees the stronger starting point and spends all six edits can take a different approach.",
        "",
        "| Workflow | Classic | Stronger incumbent only | Hard | Hard with interval support | Severe regressions | Mean hard points |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, arm in zip(
        ("Independent", "Memory expansion and review"), ARMS, strict=True
    ):
        d = stats[arm]
        lines.append(
            f"| {name} | {d['classic']}/50 | {d['incumbent_classic_rules']}/50 | {d['confirmed']}/50 | {d['supported']}/50 | {d['severe']} | {d['mean_points']:+.2f} |"
        )
    lines.extend(
        [
            "",
            "The middle comparison keeps the classic scoring rules and changes only the model to beat. Hard scoring adds larger minimum gains and a veto for severe regressions.",
            "",
            "## Tasks",
            "",
            "A check mark means the same design passed on validation and both test packs. Points measure the percentage of remaining error removed on the worse pack. A severe regression on any held-out refit scores −100.",
            "",
        ]
    )
    for family, label in FAMILIES.items():
        lines.extend(
            [
                f"### {label}",
                "",
                "| Task | Metric | Incumbent validation | Independent | Expanded |",
                "|---|---|---:|---:|---:|",
            ]
        )
        for row in rows:
            if row["family"] != family:
                continue
            t = engine.TASKS[row["task"]]
            val = row["independent"]["validation"]["incumbent"]
            cells = [
                f"{row[a]['points']:+.2f}" + (" ✓" if row[a]["confirmed"] else "")
                for a in ARMS
            ]
            lines.append(
                f"| [`{t.id}`](quality/{t.family}/{t.slug}.md) | {METRICS[t.metric]} | {val:.6g} | "
                + " | ".join(cells)
                + " |"
            )
        lines.append("")
    return "\n".join(lines)


def details(t, row, classic):
    item = incumbents.panel()[t.id]
    name = item["winner"]
    source, why = incumbents.designs(t)[name]
    i = row["index"]
    lines = [
        "## Hard Discovery",
        "",
        "Beat the incumbent below on validation and both held-out workloads. The original starter and incumbent count as two of eight trials.",
        "",
        f"**Incumbent** · {why}",
        "",
        f"The {name} design won the validation comparison. Mean {METRICS[t.metric]} on the three selection seeds was {item['models'][name]['selection']['score']:.6g}.",
        "",
        "<details><summary>Incumbent PyTorch model</summary>",
        "",
        "```python",
        source.strip(),
        "```",
        "",
        "</details>",
        "",
        "| Locked design | Validation | Pack 1 | Pack 2 | Points | Confirmed |",
        "|---|---:|---:|---:|---:|---|",
    ]
    a = row["independent"]
    lines.append(
        f"| Incumbent | {a['validation']['incumbent']:.6g} | {a['test'][0]['incumbent']:.6g} | {a['test'][1]['incumbent']:.6g} | 0.00 | — |"
    )
    for arm, label in zip(ARMS, ("Independent", "Expanded"), strict=True):
        m = row[arm]
        outcome = (
            "Severe regression" if m["severe"] else ("Yes" if m["confirmed"] else "No")
        )
        lines.append(
            f"| {label} | {m['validation']['selected']:.6g} | {m['test'][0]['selected']:.6g} | {m['test'][1]['selected']:.6g} | {m['points']:+.2f} | {outcome} |"
        )
    lines.extend(
        [
            "",
            f"[Scoring](../../../SCORING.md#hard-discovery) · [Incumbent selection](../../../results/discovery-incumbents.jsonl#L{i}) · [Proposals](../../proposals.jsonl#L{i}) · [Locked trials](../../../results/discovery-hard/sessions.jsonl#L{i}) · [Paired scores](../../../results/discovery-hard/refits.jsonl#L{i})",
            "",
            "## Classic reference experiment",
            "",
            "The following historical example uses the original starter, scoring rules and test packs. Its measurements are separate from the hard comparison.",
            "",
        ]
    )
    return classic.replace(
        "## Architectural intervention",
        "\n".join(lines) + "\n### Architectural intervention",
        1,
    )


def render(files, *, include_metrics=False):
    rows = list(verified())
    stats = summary(rows)
    if include_metrics:
        files["results/discovery-hard/summary.json"] = (
            json.dumps(stats, indent=2, allow_nan=False) + "\n"
        )
    files["discovery/README.md"] = render_index(rows, stats)
    for row in rows:
        t = engine.TASKS[row["task"]]
        path = f"discovery/quality/{t.family}/{t.slug}.md"
        files[path] = details(t, row, files[path])
