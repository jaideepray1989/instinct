"""Audit locks and recalculate the paired architecture outcomes offline."""

import csv
import io
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from statistics import mean

from . import data, experiment, policy, ranking
from .experiment import ARMS, METHODS, SEEDS

RESULTS = Path(__file__).with_name("results")
NAMES = {
    "base": "Unchanged",
    "gepa": "GEPA",
    "harness2": "Harness²",
    "portfolio": "Fixed portfolio",
}


def confirmed(task, pick, packs):
    """A gain must clear the threshold on validation and every held-out pack."""
    if pick == 0:
        return False
    opt = task.options[pick - 1]
    hard = task.suite == "discovery"
    lower = task.metric in ("nll", "rmse")

    def clears(before, after):
        value = policy.gain(task, opt, mean(before), mean(after))
        if task.track == "perf":
            return value is not None and value + 1e-12 >= 0.01
        if lower:
            threshold = max(1e-9, (0.03 if hard else 0.01) * abs(mean(before)))
        else:
            threshold = 0.005 if hard else 0.002
        return value + 1e-12 >= threshold

    if not clears(task.base.scores, opt.scores):
        return False
    for scores in packs:
        a, b = scores["0"], scores[str(pick)]
        if not clears(a, b):
            return False
        if task.track == "perf":
            continue
        pairs = list(zip(a, b, strict=True))
        if sum(y < x if lower else y > x for x, y in pairs) < 2:
            return False
        if hard and any(
            (y > x and y >= 2 * x) if lower else x - y >= 0.1 - 1e-12 for x, y in pairs
        ):
            return False
    return True


def outcomes(tasks, picks, measurements):
    if picks.keys() != measurements.keys():
        raise ValueError("Held-out coverage differs from the lock")
    rows = {}
    for key, row in picks.items():
        task = tasks[key]
        packs = measurements[key]
        expected = {"0", *map(str, row.values())}
        if len(packs) != (2 if task.suite == "discovery" else 1):
            raise ValueError(f"Wrong pack count for {key}")
        for pack in packs:
            if pack.keys() != expected or any(
                len(values) != 3
                or not all(type(v) in (int, float) and math.isfinite(v) for v in values)
                for values in pack.values()
            ):
                raise ValueError(f"Missing or invalid paired refits for {key}")
        status = {i: confirmed(task, i, packs) for i in set(row.values())}
        rows[key] = {label: int(status[index]) for label, index in row.items()}
    return rows


def load(folder=RESULTS, cache=ranking.CACHE):
    folder = Path(folder)
    plan = json.loads((folder / "plan.json").read_text())
    refits = json.loads((folder / "refits.json").read_text())
    tasks = data.load_tasks()
    if folder.resolve() == RESULTS.resolve() and set(plan["families"]) != {
        t.family for t in tasks.values()
    }:
        raise ValueError("Incomplete published benchmark")
    picks = experiment.decisions(plan, tasks, ranking.rankings(tasks, cache))
    if data.digest(picks) != plan["lock"] or refits["lock"] != plan["lock"]:
        raise ValueError("Different selection locks")
    if data.digest(refits["measurements"]) != refits["digest"]:
        raise ValueError("Changed refit measurements")
    return plan, picks, outcomes(tasks, picks, refits["measurements"])


def counts(rows, arm):
    return [sum(r[f"{arm}-{seed}"] for r in rows.values()) for seed in SEEDS]


def comparison(rows, left, right, draws=10000):
    """Keep the three repetitions together when resampling a task."""
    groups = defaultdict(list)
    pairs = Counter()
    for key, row in rows.items():
        diffs = [row[f"{left}-{s}"] - row[f"{right}-{s}"] for s in SEEDS]
        pairs.update(diffs)
        groups[key.split(".")[0]].append(sum(diffs))
    rng = Random(1729)
    scale = 100 / (len(rows) * len(SEEDS))
    samples = sorted(
        scale * sum(sum(rng.choices(group, k=len(group))) for group in groups.values())
        for _ in range(draws)
    )
    return {
        "wins": pairs[1],
        "ties": pairs[0],
        "losses": pairs[-1],
        "gap": scale * (pairs[1] - pairs[-1]),
        "interval": [samples[int(0.025 * draws)], samples[int(0.975 * draws)]],
    }


def family_interval(rows, draws=10000):
    """Resample whole architecture families, including their optimizer streams."""
    totals = Counter()
    sizes = Counter()
    for key, row in rows.items():
        family = key.split(".")[1]
        totals[family] += sum(row[f"harness2-{s}"] - row[f"gepa-{s}"] for s in SEEDS)
        sizes[family] += len(SEEDS)
    families = sorted(sizes)
    rng = Random(1729)
    samples = []
    for _ in range(draws):
        selected = rng.choices(families, k=len(families))
        samples.append(
            100 * sum(totals[k] for k in selected) / sum(sizes[k] for k in selected)
        )
    samples.sort()
    return samples[int(0.025 * draws)], samples[int(0.975 * draws)]


def paired_csv(plan, picks, rows):
    """One matched row per task and order. All indices use the inspect command's menu."""
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    columns = ["task", "order"]
    for name in ARMS:
        if name in METHODS:
            columns.extend([name + "_prompt", name + "_tools"])
        columns.extend([name + "_pick", name + "_confirmed"])
    writer.writerow(columns)
    by_family = {(fold["family"], fold["seed"]): fold for fold in plan["folds"]}
    for key in sorted(rows):
        for seed in SEEDS:
            fold = by_family[key.split(".")[1], seed]
            row = [key, seed]
            for name in ARMS:
                if name in METHODS:
                    row.extend(
                        fold["gepa"] if name == "gepa" else fold["harness2"][key]
                    )
                label = f"{name}-{seed}"
                row.extend([picks[key][label], rows[key][label]])
            writer.writerow(row)
    return stream.getvalue()


def markdown(rows):
    """The public table has one count per order. Preserve the test-time budget."""
    lines = [
        "| Policy | Probes per test task | "
        + " | ".join(f"Order {seed}" for seed in SEEDS)
        + " | Mean success |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        values = counts(rows, arm)
        probes = 2 if arm in ("base", "gepa") else 8
        totals = " | ".join(f"{n}/{len(rows)}" for n in values)
        lines.append(
            f"| {NAMES[arm]} | {probes} | {totals} | {mean(values) / len(rows):.2%} |"
        )
    return "\n".join(lines)


def render(plan, rows):
    lines = [
        f"Confirmed architecture improvements on {len(rows)} tasks",
        f"{'Harness':<19}" + "".join(f"{s:>7}" for s in SEEDS) + "     Mean",
    ]
    for arm in ARMS:
        values = counts(rows, arm)
        lines.append(
            f"{NAMES[arm]:<19}"
            + "".join(f"{n:7}" for n in values)
            + f"  {mean(values) / len(rows):7.2%}"
        )
    lines.append("\nMean success rate by task source")
    lines.append(
        f"{'Suite':<15}{'Tasks':>5}" + "".join(f"{NAMES[k]:>17}" for k in ARMS)
    )
    for suite in data.COUNTS:
        group = {key: r for key, r in rows.items() if key.startswith(suite + ".")}
        if group:
            rates = [mean(counts(group, k)) / len(group) for k in ARMS]
            lines.append(
                f"{suite:<15}{len(group):>5}"
                + "".join(f"{rate:17.2%}" for rate in rates)
            )
    lines.append("\nPaired differences in percentage points (95% task bootstrap)")
    for a, b in (
        ("harness2", "gepa"),
        ("gepa", "base"),
        ("harness2", "base"),
        ("harness2", "portfolio"),
    ):
        c = comparison(rows, a, b)
        low, high = c["interval"]
        lines.append(
            f"{NAMES[a]} vs {NAMES[b]}  {c['gap']:+.2f} [{low:+.2f}, {high:+.2f}]"
            f"   {c['wins']}/{c['ties']}/{c['losses']} wins/ties/losses over {len(SEEDS)} orders"
        )
    if len(plan["families"]) > 1:
        low, high = family_interval(rows)
        lines.append(
            f"Harness² vs GEPA, resampling whole families  [{low:+.2f}, {high:+.2f}]"
        )
    lines.append("\nKeep one fitted component and reset the other")
    for method in METHODS:
        for field in ("prompt", "tools"):
            rate = mean(counts(rows, method + "_" + field)) / len(rows)
            lines.append(f"{NAMES[method]} {field} only  {rate:.2%}")
    n = len(rows) * len(SEEDS)
    training = sum(f["stats"]["calls"] for f in plan["folds"])
    lines.extend(
        [
            "\nRollouts across all orders (two probes each)",
            f"GEPA  {training} train/dev + {n} held-out = {training + n}",
            f"Harness²  {4 * n} held-out   Fixed portfolio  {4 * n} held-out   Unchanged  {n} held-out",
        ]
    )
    return "\n".join(lines)
