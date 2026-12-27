"""Rebuild the paper index and a paired scorecard from evaluator records."""

import argparse
import json
from collections import Counter
from pathlib import Path

from benchmark.autoresearch import engine

from .analysis import pairs, summarize
from .evaluate import PACKS, verified
from .retrieval import CARDS, LABELS, PLAN, ROOT, notes


def index():
    cards = list(map(json.loads, CARDS.read_text().splitlines()))
    rows = [
        "# Literature memory for architecture search",
        "",
        f"[Experiment](README.md) · [Paired results](RESULTS.md) · [Source cards](papers.jsonl) · {len(cards)} notes from {len({r['arxiv'] for r in cards})} papers",
        "",
        "Each entry summarizes an arXiv abstract. The limitation and proposed check are our interpretation. A proposed check may require edits outside a particular task's search space. Use the local constraints to decide whether it applies.",
        "",
    ]
    for family, label in LABELS.items():
        rows.extend(
            [
                f"## {label.capitalize()} (`{family}`)",
                "",
                "[Reflect graph](graphs/" + family + ".json)",
                "",
            ]
        )
        for r in cards:
            if r["family"] != family:
                continue
            key = f"{r['arxiv']}v{r['version']}"
            rows.extend(
                [
                    f"### {r['question']}",
                    "",
                    r["insight"],
                    "",
                    f"**Transfer risk** · {r['limit']}",
                    "",
                    f"**Suggested check** · {r['check']}",
                    "",
                    f"[{r['title'].replace('<', '&lt;')}](https://arxiv.org/abs/{key}) · `{family}/{key}`",
                    "",
                ]
            )
    return "\n".join(rows)


def signed(x):
    return f"{100 * x:+.1f}"


def line(label, stat):
    p = stat["pack1"]
    plain = p["plain"]["confirmed"]
    reflect = p["reflect"]["confirmed"]
    return f"| {label} | {stat['pairs']} | {plain} | {reflect} | {signed((reflect - plain) / stat['pairs'])} | {stat['different_choices']} |"


def scorecard(rows, report):
    n = report["pairs"]
    out = [
        "# Astra High with and without paper memory",
        "",
        "[Design and interpretation](README.md) · [Paper index](PAPERS.md) · [Full statistics](results/summary.json) · [Lock receipts](results/receipts.json)",
        "",
        f"Each arm made {n} continuation decisions from {len({r['task'] for r in rows})} fixed plateaus and three independent researcher contexts. A break must pass the [practical gain and quality rules](../autoresearch/SCORING.md) on validation and the held-out pack. An interval-supported break meets a stricter seed criterion.",
        "",
        "| Endpoint | Astra High | High + Reflect | Difference in percentage points |",
        "|---|---:|---:|---:|",
    ]

    def metric(label, x, y):
        out.append(
            f"| {label} | {x}/{n} ({x / n:.1%}) | {y}/{n} ({y / n:.1%}) | {signed((y - x) / n)} |"
        )

    for p, name in zip(PACKS, ("Primary", "Replication"), strict=True):
        metric(name + " confirmed", *(report[p][a]["confirmed"] for a in PLAN["arms"]))
    metric(
        "Confirmed in both packs", *(report[a]["confirmed_both"] for a in PLAN["arms"])
    )
    metric(
        "Interval support in both packs",
        *(report[a]["supported_both"] for a in PLAN["arms"]),
    )
    for trial in ("5", "7", "8"):
        metric(
            "Validation threshold reached by trial " + trial,
            *(report[a]["validation"][trial] for a in PLAN["arms"]),
        )
    out.extend(
        [
            "",
            f"The opening batch differed in {report['different_openings']}/{n} pairs after ignoring proposal order. The final architecture differed in {report['different_choices']}/{n}. Across all six contexts there were {report['distinct_locked_architectures']} distinct task and architecture combinations. On {report['unanimous_tasks']} tasks all six researchers chose the same architecture.",
            "",
            "## Paired outcomes",
            "",
            "For each interval, average the three paired break differences per task and resample the 30 tasks with replacement 20,000 times. Shared research contexts, underlying data sources and correlated tasks limit the interpretation of these descriptive 95% intervals. The replication changes evaluation examples and model initialization seeds while keeping the original decisions.",
            "",
            "| Pack | Both broke | Plain only | Reflect only | Neither | 95% interval for Reflect minus plain, pp |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for p in PACKS:
        d = report[p]
        low, high = d["paired_task_interval"]
        out.append(
            f"| [{p}](results/{p}.jsonl) | {d['both']} | {d['plain_only']} | {d['reflect_only']} | {d['neither']} | [{signed(low)}, {signed(high)}] |"
        )
    out.extend(
        [
            "",
            "The continuous comparison below counts any eligible test gain difference over 1e-9. A failed gate loses to an eligible model. Two failures tie. Small numerical wins can fall below the confirmation threshold.",
            "",
            "| Pack | Higher objective for plain | Ties | Higher objective for Reflect |",
            "|---|---:|---:|---:|",
        ]
    )
    for p in PACKS:
        d = report[p]
        out.append(f"| {p} | {d['plain_wins']} | {d['ties']} | {d['reflect_wins']} |")
    out.extend(
        [
            "",
            "## Primary results by group",
            "",
            "Counts in the last column refer to different locked architectures. Each section partitions the same pairs.",
            "",
            "| Group | Pairs | Plain confirmed | Reflect confirmed | Difference, pp | Different choices |",
            "|---|---:|---:|---:|---:|---:|",
            line("All", report),
        ]
    )
    for group in ("order", "track", "family"):
        for label, stat in sorted(report["by_" + group].items()):
            out.append(line(f"{group} · {label}", stat))
    cards = {
        r["task"]: notes(engine.TASKS[r["task"]])
        for r in rows
        if r["seed"] == PLAN["order_seeds"][0]
    }
    seen = Counter(v.split()[0] for note in cards.values() for v in note.values())
    picks = Counter(r["reflect"]["selection"]["attributed_selection"] for r in rows)
    out.extend(
        [
            "",
            "## What was retrieved",
            "",
            f"At least one card appeared on {sum(bool(x) for x in cards.values())} of {len(cards)} tasks. Researchers attributed a batch or last edit to a paper in {report['reflect']['attributed_sessions']}/{n} continuations. The locked model came from an attributed submission in {report['reflect']['attributed_selections']}/{n}. The first submission covers three candidates. Attribution is self-reported and cannot establish that the paper caused a selection.",
            "",
            "| Card | Tasks shown per repeat | Submissions citing it across repeats | Locked models from those submissions |",
            "|---|---:|---:|---:|",
        ]
    )
    for key, count in sorted(seen.items()):
        out.append(
            f"| [{key}](https://arxiv.org/abs/{key.split('/')[1]}) | {count} | {report['attributions'].get(key, 0)} | {picks[key]} |"
        )
    out.extend(
        [
            "",
            "## Per-task decisions",
            "",
            "Each count is out of three orders. The final column gives the two local card IDs in order, if present. The [sessions](results/sessions.jsonl) preserve the proposals, validation fits, Reflect decisions and locks. Use the same line number in each pack file to find the refits.",
            "",
            "| Task | Plain primary | Reflect primary | Plain replicated in both | Reflect replicated in both | Cards |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for k in sorted(cards):
        t = engine.TASKS[k]
        subset = [r for r in rows if r["task"] == k]
        totals = [
            sum(all(r[a][p]["plateau"]["confirmed"] for p in ps) for r in subset)
            for ps in (PACKS[:1], PACKS)
            for a in PLAN["arms"]
        ]
        card_ids = ", ".join(x.split()[0] for x in cards[k].values()) or "None"
        out.append(
            f"| [{k}](../autoresearch/{t.suite}/{t.track}/{t.family}/{t.slug}.md) | "
            + " | ".join(map(str, totals))
            + f" | {card_ids} |"
        )
    return "\n".join(out) + "\n"


def render(folder):
    rows = pairs(verified(folder))
    summary = summarize(rows)
    return {
        folder / "summary.json": json.dumps(
            summary, sort_keys=True, allow_nan=False, indent=2
        )
        + "\n",
        folder.parent / "PAPERS.md": index(),
        folder.parent / "RESULTS.md": scorecard(rows, summary),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for path, body in render(args.results).items():
        if args.check:
            if path.read_text() != body:
                raise SystemExit(f"Stale file {path}")
        else:
            path.write_text(body)
    print("Checked all paired sessions, paper decisions, refits and both test packs.")
