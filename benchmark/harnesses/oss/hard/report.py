"""Audit the same-effort control, sources of error and optimizer differences."""

from statistics import mean

from benchmark.harness.data import digest

from ... import experiment as exp
from ...report import LABELS, aggregate
from .. import scoring
from .. import suite as standard
from . import judge, protocol, suite


def control_scores(panel):
    """Compute original starter accuracy for the matched low-effort reference."""
    rows = list(panel.episodes.values())
    record, cached = suite.load(rows, suite.study(rows), protocol.CONTROL, True)
    if (
        digest(record)
        != "bad40e6c554c9ad557b38d0ce4454480ba48988d414ee6c0fc332477c6fa4382"
    ):
        raise ValueError("Published low-effort control responses changed")
    return {k: scoring.score(r, cached[k][0][1]) for k, r in panel.episodes.items()}


def controls(panel, traces, baseline):
    """Score the simple task and both parts of the hard task for the starter."""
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


def accept_desk_array(output):
    """Post-hoc sensitivity only. Never called during fitting or strict replay."""
    plan = output["plan"]
    if (
        isinstance(plan, list)
        and len(plan) == 2
        and isinstance(plan[0], list)
        and len(plan[0]) == 1
        and type(plan[0][0]) is int
    ):
        return {**output, "plan": [plan[0][0], plan[1]]}
    return output


def accept_wrapped_plan(output):
    """Allow one extra list around a pair without changing either value."""
    plan = output["plan"]
    if (
        isinstance(plan, list)
        and len(plan) == 1
        and isinstance(plan[0], list)
        and len(plan[0]) == 2
    ):
        return {**output, "plan": plan[0]}
    return output


def sensitivity(panel, traces):
    """Keep every fitted policy fixed and change only the final readout."""

    def value(key, trace, mode):
        row = panel.episodes[key]
        if mode == "decision":
            return scoring.score(row, trace["output"]["decision"])
        output = trace["output"]
        if mode == "both":
            output = accept_wrapped_plan(output)
        if row["task"] == "when2call-clarify":
            output = accept_desk_array(output)
        return judge.grade(row, panel.states[key], {"output": output})["joint"]

    results = {}
    for mode in ("decision", "desk", "both"):
        scores = {
            name: {
                label: {key: value(key, trace, mode) for key, trace in group.items()}
                for label, group in runs.items()
            }
            for name, runs in traces.items()
        }
        _, results[mode] = aggregate(scores)
    return results


def render():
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
        f"{panel.model} · starter on the same held-out requests",
        "Control uses the original format and mixed tasks. Hard packets group by task.",
        "Decision and Joint require the four-item hard response format.",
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
        f"Development · perfect starters   control {perfect}/{len(dev)}, hard "
        f"{sum(start == n for _, n, start, _, _ in dev)}/{len(dev)}"
    )
    lines.append(
        f"Hard development · {sum(best > start for _, _, start, best, _ in dev)}/{len(dev)} starters can improve, "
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
    checks = sensitivity(panel, traces)
    lines.extend(
        [
            "",
            "Post-hoc checks on the same outputs · no refitting",
            f"{'Scoring':<28}{'Starter':>10}{'GEPA':>10}{'Harness²':>10}",
        ]
    )
    for name, values in [
        ("Strict (primary)", macro),
        ("Accept [ID] for desk ID", checks["desk"]),
        ("Also accept wrapped pair", checks["both"]),
        ("Decision in valid format", checks["decision"]),
    ]:
        lines.append(
            f"{name:<28}" + "".join(f"{100 * values[k]:10.2f}" for k in LABELS)
        )
    return "\n".join(lines)


if __name__ == "__main__":
    print(render())
