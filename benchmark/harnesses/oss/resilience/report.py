"""Separate decision quality, plan reliability and the effect of the one helper."""

from collections import Counter
from statistics import mean

from benchmark.harness.data import digest

from ... import experiment as exp
from ...report import LABELS, aggregate
from .. import scoring
from .. import suite as standard
from ..hard import contracts, decoding
from ..hard import suite as hard
from ..hard.report import pairs
from . import suite


def components(panel, traces):
    """Use the same frozen decisions to score each stage and the no-helper control."""
    results = {}
    for name, group in traces.items():
        results[name] = {}
        for label, run in group.items():
            outputs = {}
            for k, trace in run.items():
                row, states = panel.episodes[k], panel.states[k]
                scores = suite.grade(row, states, trace)
                first, second = trace["calls"][:2]
                before = {
                    "output": {
                        "decision": first["decision"],
                        "plans": [first["plan"], second["plan"]],
                    }
                }
                scores["unaided"] = suite.grade(row, states, before)["joint"]
                outputs[k] = scores
            results[name][label] = outputs
    return results


def extract(results, metric, keys=None):
    return {
        name: {
            label: {
                k: score[metric]
                for k, score in group.items()
                if keys is None or k in keys
            }
            for label, group in runs.items()
        }
        for name, runs in results.items()
    }


def checks(panel, keys):
    """Exclude an entire request from the sensitivity check if any prompt has a bad shape."""
    clean = set()
    changed = total = invalid = 0
    for k in keys:
        name = panel.episodes[k]["task"]
        valid = True
        for _, decision, first, _, second in panel.answers[k]:
            if not decoding.valid_plan(name, second):
                invalid += 1
            if (
                not decision
                or not decoding.valid_plan(name, first)
                or not decoding.valid_plan(name, second)
            ):
                valid = False
        if valid:
            clean.add(k)
        decision = panel.answers[k][0][1]
        if scoring.score(panel.episodes[k], decision):
            total += 1
            old, new = [
                contracts.expected(name, state, decision) for state in panel.states[k]
            ]
            changed += old != new
    return clean, changed, total, invalid


def transfer(panel):
    """Keep the Hard policy on reservation and submit its matched follow-up as is."""
    base = hard.Suite()
    _, traces = exp.frozen(base, hard.RESULTS)
    scores = {}
    for name, group in traces.items():
        scores[name] = {}
        for label, run in group.items():
            outputs = {}
            for key, original in run.items():
                prompt = original["calls"][0]["prompt"]
                decision = original["output"]["decision"]
                first = original["output"]["plan"]
                _, paired, _, _, second = panel.answers[key][prompt]
                if digest(paired) != digest(decision):
                    raise ValueError("Mismatched first-stage decisions")
                outputs[key] = {
                    "output": {"decision": decision, "plans": [first, second]}
                }
            scores[name][label] = panel.score(outputs)
    return scores


def render():
    panel = suite.Suite()
    plan, traces = exp.frozen(panel, suite.RESULTS)
    if traces.keys() != panel.catalog.keys():
        raise ValueError("Expected all resilience jobs")
    results = components(panel, traces)
    scores = extract(results, "joint")
    table, macro = aggregate(scores)
    keys = exp.test_keys(traces)
    clean, changed, total, invalid = checks(panel, keys)
    header = "".join(f"{name:>14}" for name in LABELS.values())

    def row(name, metrics):
        return f"{name:<36}" + "".join(f"{100 * metrics[k]:14.2f}" for k in LABELS)

    dev = list(standard.headroom(panel))
    dev_means = {"starter": mean(start / n for _, n, start, _, _ in dev)}
    for method in exp.METHODS:
        dev_means[method] = mean(
            run["stats"]["best_score"]
            for runs in plan["runs"].values()
            for label, run in runs.items()
            if label.startswith(method + "-")
        )
    lines = [
        f"Resilience · {panel.model} · {len(keys)} held-out requests",
        f"{'Equal-weight accuracy, %':<36}" + header,
        row("Development · both plans", dev_means),
        row("Test · decision only", aggregate(extract(results, "decision"))[1]),
        row(
            "Test · decision and reservation", aggregate(extract(results, "initial"))[1]
        ),
        row("Test · decision and dispatch", aggregate(extract(results, "updated"))[1]),
        row("Test · both without helper", aggregate(extract(results, "unaided"))[1]),
        row("Test · reuse Hard policy", aggregate(transfer(panel))[1]),
        row("Test · both with policy (primary)", macro),
    ]
    if all(set(group["starter"]) & clean for group in scores.values()):
        lines.append(
            row(
                f"Well-formed for all prompts ({len(clean)})",
                aggregate(extract(results, "joint", clean))[1],
            )
        )
    lines.extend(
        [
            "",
            f"Reference plan changed for {changed}/{total} correct unoptimized source decisions.",
            f"Malformed update plans after decoding   {invalid}/{len(keys) * 3}",
            f"Development · {sum(start < best for _, _, start, best, _ in dev)}/{len(dev)} jobs have headroom. Best of 30 per job averages {100 * mean(best / n for _, n, _, best, _ in dev):.2f}%.",
            "",
            "Matched hard and resilience test results · each difficulty fitted independently",
            f"{'Harness':<22}{'Hard base':>11}{'New base':>11}{'Hard GEPA':>12}{'New GEPA':>11}{'Hard H²':>11}{'New H²':>11}",
        ]
    )
    past, hard_macro = aggregate(hard.replay())
    for name, current in [*table.items(), ("Mean", macro)]:
        previous = hard_macro if name == "Mean" else past[name]
        lines.append(
            f"{name:<22}"
            + "".join(
                f"{100 * previous[m]:{12 if m == 'gepa' else 11}.2f}{100 * current[m]:11.2f}"
                for m in LABELS
            )
        )
    lines.extend(["", "Per-seed test means and helper use across seeds"])
    for method in exp.METHODS:
        labels = [f"{method}-{seed}" for seed in exp.SEEDS]
        phases = Counter(
            trace["calls"][2]["phase"] if len(trace["calls"]) == 3 else "none"
            for group in traces.values()
            for label in labels
            for trace in group[label].values()
        )
        rescued = Counter(
            run[label][key]["calls"][2]["phase"]
            for name, run in traces.items()
            for label in labels
            for key, score in results[name][label].items()
            if score["joint"] and not score["unaided"]
        )
        calls = sum(
            runs[label]["calls"] for runs in plan["runs"].values() for label in labels
        )
        seeds = "  ".join(
            f"{seed} = {100 * mean(mean(group[label].values()) for group in scores.values()):.2f}"
            for seed, label in zip(exp.SEEDS, labels, strict=True)
        )
        lines.append(f"{LABELS[method]:<10} {seeds}   {calls} fitting executions")
        lines.append(
            f"  Helper allocation   reservation {phases[0]}, dispatch {phases[1]}, unused {phases['none']}"
        )
        lines.append(
            f"  Incorrect to correct   reservation {rescued[0]}, dispatch {rescued[1]}"
        )
    diffs = list(pairs(scores))
    lines.append(
        f"Paired requests across seeds   {sum(d > 0 for d in diffs)} favor GEPA, {sum(d < 0 for d in diffs)} favor supervised Harness², {diffs.count(0)} tied"
    )
    return "\n".join(lines)


if __name__ == "__main__":
    print(render())
