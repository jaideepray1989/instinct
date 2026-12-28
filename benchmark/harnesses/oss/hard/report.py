"""Audit the same-effort control, sources of error and optimizer differences."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from benchmark.harness.data import digest

from ... import experiment as exp
from ...report import LABELS, aggregate
from .. import scoring
from .. import suite as standard
from . import decoding, judge, protocol, suite


def control_scores(panel):
    """Compute original unoptimized accuracy for the matched low-effort reference."""
    rows = list(panel.episodes.values())
    record, cached = suite.load(rows, suite.study(rows), protocol.CONTROL, True)
    if (
        digest(record)
        != "bad40e6c554c9ad557b38d0ce4454480ba48988d414ee6c0fc332477c6fa4382"
    ):
        raise ValueError("Published low-effort control responses changed")
    return {k: scoring.score(r, cached[k][0][1]) for k, r in panel.episodes.items()}


def controls(panel, traces, baseline):
    """Score the simple task and both parts of the hard task for the unoptimized harness."""
    for name, group in traces.items():
        keys = group["starter"]
        grades = [
            judge.grade(panel.episodes[k], panel.states[k], trace)
            for k, trace in keys.items()
        ]
        yield (
            name,
            len(keys),
            int(sum(baseline[k] for k in keys)),
            sum(g["semantic"] for g in grades),
            sum(g["joint"] for g in grades),
        )


def pairs(scores):
    """Compare each test request once, summing paired correctness over seeds."""
    left, right = exp.METHODS
    for group in scores.values():
        for key in group["starter"]:
            yield sum(
                group[f"{left}-{seed}"][key] - group[f"{right}-{seed}"][key]
                for seed in exp.SEEDS
            )


def format_audit(panel):
    """Count structural edits once per response, independent of the selected policy."""
    edits = Counter()
    for key, replies in panel.raw_replies.items():
        task = panel.episodes[key]["task"]
        for reply in replies:
            decoded, changes = decoding.normalize(task, reply)
            if changes:
                edits["repaired"] += 1
                edits.update(changes)
            if len(decoded) != 4 or not decoding.valid_plan(task, decoded[3]):
                edits["unresolved"] += 1
    return edits


def sensitivity(panel, traces):
    """Separate prompt choice, helper effects and remaining representation errors."""
    # Apply the same exclusion to every arm, regardless of the prompts selected.
    clean = {
        k
        for k, answers in panel.answers.items()
        if panel.episodes[k]["split"] == "test"
        and all(
            decision is not None
            and decoding.valid_plan(panel.episodes[k]["task"], plan)
            for _, decision, plan in answers
        )
    }

    def value(key, trace, mode):
        row = panel.episodes[key]
        if mode == "decision":
            return scoring.score(row, trace["output"]["decision"])
        proposal = trace["calls"][0] if mode == "prompt" else trace["output"]
        return judge.grade(row, panel.states[key], {"output": proposal})["joint"]

    results = {}
    for mode in ("decision", "prompt", "clean"):
        scores = {
            name: {
                label: {
                    key: value(key, trace, mode)
                    for key, trace in group.items()
                    if mode != "clean" or key in clean
                }
                for label, group in runs.items()
            }
            for name, runs in traces.items()
        }
        _, results[mode] = aggregate(scores)
    return len(clean), results


def previous_policies(panel, plan, path):
    """Re-execute the verified pre-normalization artifacts with the current decoder."""
    previous = json.loads(Path(path).read_text(encoding="utf-8"))
    if (
        digest(previous)
        != "aedd7756e920bd563e881700a0d820c0f5a14ba4793588de33a227c3eed88a69"
    ):
        raise ValueError("Expected the published hard plan from commit 2a19baa")
    scores = {}
    changes = 0
    for name, slots in previous["runs"].items():
        task = panel.catalog[name]
        artifacts = {label: run["artifact"] for label, run in slots.items()}
        changes += sum(
            artifact != plan["runs"][name][label]["artifact"]
            for label, artifact in artifacts.items()
        )
        scores[name] = {
            label: panel.score(exp.apply(panel, task, artifact))
            for label, artifact in {"starter": task.starter, **artifacts}.items()
        }
    return changes, aggregate(scores)[1]


def render(previous_plan=None):
    panel = suite.Suite()
    plan, traces = exp.frozen(panel, suite.RESULTS)
    if traces.keys() != panel.catalog.keys():
        raise ValueError("Expected the full published hard panel")
    scores = {
        name: {arm: panel.score(rows) for arm, rows in group.items()}
        for name, group in traces.items()
    }
    table, macro = aggregate(scores)
    lines = [
        f"{panel.model} · unoptimized harness on the same held-out requests",
        "Control uses the original format and mixed tasks. Hard packets group by task.",
        "All hard plans pass through the same decoder before helper selection.",
        f"{'Harness':<22} {'Test':>6} {'Control':>9} {'Decision':>10} {'Joint':>7} {'Plan errors*':>14}",
    ]
    baseline = control_scores(panel)
    control = list(controls(panel, traces, baseline))
    for name, n, simple, decision, joint in control:
        lines.append(
            f"{name:<22} {n:6} {simple:9} {decision:10} {joint:7} {decision - joint:14}"
        )
    lines.append(
        f"{'Equal-weight mean, %':<29}"
        + "".join(
            f"{100 * mean(row[i] / row[1] for row in control):{width}.2f}"
            for i, width in [(2, 10), (3, 11), (4, 8)]
        )
    )
    lines.append("* Incorrect plan despite a correct source decision.")
    dev = list(standard.headroom(panel))
    perfect = sum(
        all(baseline[k] for k in panel.examples(task)["dev"])
        for task in panel.catalog.values()
    )
    lines.append(
        f"Development · perfect unoptimized harnesses   control {perfect}/{len(dev)}, hard "
        f"{sum(start == n for _, n, start, _, _ in dev)}/{len(dev)}"
    )
    lines.append(
        f"Hard development · {sum(best > start for _, _, start, best, _ in dev)}/{len(dev)} harnesses can improve, "
        f"mean {100 * mean(start / n for _, n, start, _, _ in dev):.2f} to {100 * mean(best / n for _, n, _, best, _ in dev):.2f} at best"
    )
    lines.extend(["", "Hard test · equal-weight means by optimizer seed"])
    for method in exp.METHODS:
        by_seed = [
            mean(mean(group[f"{method}-{s}"].values()) for group in scores.values())
            for s in exp.SEEDS
        ]
        calls = sum(
            run["calls"]
            for runs in plan["runs"].values()
            for label, run in runs.items()
            if label.startswith(method + "-")
        )
        lines.append(
            f"{LABELS[method]:<10}"
            + "".join(
                f" {s} = {100 * v:.2f} "
                for s, v in zip(exp.SEEDS, by_seed, strict=True)
            )
            + f" mean = {100 * macro[method]:.2f}   {calls} fitting executions"
        )
    gap = macro["gepa"] - macro["harness2"]
    lines.append(f"GEPA minus supervised Harness²   {100 * gap:+.2f} points")
    for unit, diffs in [
        ("harnesses", [round(r["gepa"] - r["harness2"], 12) for r in table.values()]),
        ("requests", list(pairs(scores))),
    ]:
        wins = sum(d > 0 for d in diffs)
        losses = sum(d < 0 for d in diffs)
        lines.append(
            f"Across {len(diffs)} {unit}   {wins} favor GEPA, {losses} favor Harness², {len(diffs) - wins - losses} tied"
        )
    edits = format_audit(panel)
    count, checks = sensitivity(panel, traces)
    lines.extend(
        [
            "",
            f"Decoder · {edits['repaired']} of {sum(map(len, panel.answers.values()))} responses normalized before optimization",
            (
                f"{edits['wrapped first field'] + edits['wrapped second field']} scalar wrappers, {edits['wrapped pair']} pair wrappers, "
                f"{edits['redundant call']} explicit actions with an extra call"
            ),
            f"{edits['unresolved']} unresolved plans retained for strict grading",
            f"{'Held-out accuracy, %':<40}"
            + "".join(f"{label:>13}" for label in LABELS.values()),
        ]
    )
    comparisons = [
        ("Full harness (primary)", macro),
        ("Selected prompt without helper", checks["prompt"]),
        ("Source decision only", checks["decision"]),
        (f"All prompts well-formed ({count} requests)", checks["clean"]),
    ]
    if previous_plan:
        changes, previous = previous_policies(panel, plan, previous_plan)
        comparisons.append(("Previous policies, current decoder", previous))
    for name, values in comparisons:
        lines.append(
            f"{name:<40}" + "".join(f"{100 * values[k]:13.2f}" for k in LABELS)
        )
    if previous_plan:
        lines.append(f"Refitting changed {changes} prompt or tool policies.")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--previous-plan",
        type=Path,
        help="Compare with frozen policies from commit 2a19baa",
    )
    print(render(parser.parse_args().previous_plan))
