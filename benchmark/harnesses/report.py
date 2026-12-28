"""Hold task weights fixed, even when sample sizes differ."""

from statistics import mean

from .experiment import METHODS, SEEDS

LABELS = {"starter": "Unoptimized", "gepa": "GEPA", "harness2": "Harness²"}


def aggregate(scores):
    """Average episodes within a run, then seeds within each harness."""
    table = {}
    for name, rows in scores.items():
        if not rows["starter"] or any(
            v.keys() != rows["starter"].keys() for v in rows.values()
        ):
            raise ValueError("Expected paired episodes for every optimizer")
        table[name] = {"starter": mean(rows["starter"].values())}
        for method in METHODS:
            table[name][method] = mean(
                mean(rows[f"{method}-{seed}"].values()) for seed in SEEDS
            )
    macro = {label: mean(row[label] for row in table.values()) for label in LABELS}
    return table, macro


def render(scores, model="GPT-6 Luna"):
    table, macro = aggregate(scores)
    noun = "task" if len(table) == 1 else "tasks"
    lines = [
        f"{len(table)} harness optimization {noun} · held-out scores out of 100",
        f"{model} cached responses · Harness² uses supervised training feedback",
        f"{'Harness':<22} {'Examples':>9}"
        + "".join(f"{label:>13}" for label in LABELS.values()),
    ]
    for name, row in table.items():
        n = len(scores[name]["starter"])
        lines.append(
            f"{name:<22} {n:>9}" + "".join(f"{100 * row[k]:13.2f}" for k in LABELS)
        )
    lines.append(
        f"{'Equal-weight mean':<32}"
        + "".join(f"{100 * macro[k]:13.2f}" for k in LABELS)
    )
    for method in METHODS:
        improvements = [
            round(row[method] - row["starter"], 12) for row in table.values()
        ]
        wins = sum(v > 0 for v in improvements)
        losses = sum(v < 0 for v in improvements)
        lines.append(
            f"{LABELS[method]} vs unoptimized  {100 * (macro[method] - macro['starter']):+.2f} points"
            f"   {wins} improved, {len(table) - wins - losses} tied, {losses} regressed"
        )
    return "\n".join(lines)
