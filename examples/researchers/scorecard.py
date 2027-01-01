"""Project the three scored runs per task to a small, replayable scorecard."""

import csv
import re
from collections import Counter
from pathlib import Path
from statistics import mean

ARCHIVE = Path(__file__).with_name("paired.csv")
ARMS = ("Ada", "Bo", "Hybrid")
EDITS = {
    "search": 7,
    "transfer": 7,
    "plateau": 4,
    "diagnosis": 7,
    "discovery": 6,
    "interactions": 3,
}
METRICS = ("success", "confirmed", "points")
BINARY = ("0", "1")
FIELDS = [
    "task_id",
    *(f"{arm.lower()}_{metric}" for metric in METRICS for arm in ARMS),
    "first_bo_edit",
    "selected_from",
    "changed_vs_ada",
]


def make_row(task_id, runs, scores, routes) -> dict[str, str]:
    """Keep only paired outcomes and routing decisions from the verified records."""
    suite = task_id.partition(".")[0]
    row = {"task_id": task_id}
    models = {}
    for arm in ARMS:
        run, score = runs[arm], scores[arm]
        selected = run["lock"]["selected"]
        if not (
            task_id == run["task"] == score["task"]
            and run["commitment"] == score["commitment"]
            and selected == score["selected"]
        ):
            raise ValueError(f"Mismatched lock and score for {task_id} / {arm}")
        models[arm] = run["trials"][selected - 1]["candidate"]
        assessment = score["assessment"]
        success = assessment["confirmed"]
        if suite == "diagnosis":
            success = score["diagnosis"]["solved"]
        elif suite == "interactions":
            success = score["interactions"]["correct"]
        elif suite == "plateau":
            success = score["plateau"]["confirmed"]
        key = arm.lower()
        row[f"{key}_success"] = "" if success is None else str(int(success))
        row[f"{key}_confirmed"] = str(int(assessment["confirmed"]))
        row[f"{key}_points"] = str(assessment.get("points", ""))

    route = routes["Hybrid"]
    authors = {step["trial"]: step["agent"] for step in route["steps"]}
    first = route["first_bo"]
    row["first_bo_edit"] = "" if first is None else str(first)
    row["selected_from"] = authors.get(scores["Hybrid"]["selected"], "fixed")
    # Bo can independently propose Ada's eventual choice, or displace a later Ada edit.
    row["changed_vs_ada"] = str(int(models["Hybrid"] != models["Ada"]))
    return row


def _check_outcomes(row, suite):
    task = row["task_id"]
    unresolved = suite == "interactions" and all(
        row[f"{arm.lower()}_success"] == "" for arm in ARMS
    )
    for arm in ARMS:
        key = arm.lower()
        success, gain = row[f"{key}_success"], row[f"{key}_confirmed"]
        if (not unresolved and success not in BINARY) or gain not in BINARY:
            raise ValueError(f"Expected binary outcomes for {task}")
        if suite == "diagnosis":
            if success == "1" and gain == "0":
                raise ValueError(f"Diagnosis requires a confirmed repair for {task}")
        elif suite != "interactions" and success != gain:
            raise ValueError(f"Success must equal confirmed gain for {task}")
        points = row[f"{key}_points"]
        if suite == "discovery":
            if not -100 <= float(points) <= 100:
                raise ValueError(f"Invalid Discovery points for {task}")
        elif points:
            raise ValueError(f"Unexpected Discovery points for {task}")

    # Hybrid inherits Ada's pre-edit prediction, even if the final model changes.
    if suite == "interactions" and row["ada_success"] != row["hybrid_success"]:
        raise ValueError(f"Interaction predictions should agree for {task}")
    if row["changed_vs_ada"] == "0" and any(
        row[f"ada_{m}"] != row[f"hybrid_{m}"] for m in METRICS
    ):
        raise ValueError(f"Same model and prediction scored differently for {task}")


def _checked(rows):
    rows = list(rows)
    if not rows:
        raise ValueError("Expected at least one paired task")
    seen = set()
    for row in rows:
        if (
            not isinstance(row, dict)
            or row.keys() != set(FIELDS)
            or not all(isinstance(x, str) for x in row.values())
        ):
            raise ValueError("Expected one string per scorecard field")
        task = row["task_id"]
        suite = task.partition(".")[0]
        if suite not in EDITS or not re.fullmatch(
            r"[a-z]+(\.[a-z0-9][a-z0-9-]*){2}", task
        ):
            raise ValueError(f"Invalid task ID {task!r}")
        if task in seen:
            raise ValueError(f"Duplicate task {task}")
        seen.add(task)

        first, source = row["first_bo_edit"], row["selected_from"]
        if first and first not in {str(i) for i in range(3, EDITS[suite] + 1)}:
            raise ValueError(f"Invalid first Bo edit for {task}")
        changed = row["changed_vs_ada"]
        if source not in ("Ada", "Bo", "fixed") or changed not in BINARY:
            raise ValueError(f"Invalid selection for {task}")
        if not first and (source == "Bo" or changed == "1"):
            raise ValueError(f"Selection requires a switch for {task}")
        _check_outcomes(row, suite)
    return rows


def write_csv(path, rows):
    rows = _checked(rows)
    with Path(path).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path=ARCHIVE):
    with Path(path).open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        try:
            if reader.fieldnames != FIELDS:
                raise ValueError("Unexpected scorecard header")
            return _checked(reader)
        except csv.Error as error:
            raise ValueError(f"Invalid scorecard CSV in {path}: {error}") from error


def _paired(rows, opponent):
    delta = Counter(
        int(r["hybrid_success"]) - int(r[f"{opponent}_success"]) for r in rows
    )
    return f"{delta[1]}/{delta[0]}/{delta[-1]}"


def _counts(rows, metric):
    ada, bo, hybrid = (
        sum(int(r[f"{arm.lower()}_{metric}"]) for r in rows) for arm in ARMS
    )
    return f"{ada:5d}{bo:5d}{hybrid:7d}"


def render(rows) -> str:
    """Count each task once. Paired wins and losses compare session successes."""
    rows = _checked(rows)
    lines = [
        "                   Session successes   Confirmed gains  Hybrid wins/ties/losses",
        "Suite           n    Ada   Bo Hybrid    Ada   Bo Hybrid      vs Ada       vs Bo",
    ]
    groups = {suite: [] for suite in EDITS}
    for row in rows:
        groups[row["task_id"].partition(".")[0]].append(row)
    groups["overall"] = rows
    for suite, group in groups.items():
        if not group:
            continue
        scored = [r for r in group if r["ada_success"] != ""]
        lines.append(
            f"{suite.capitalize():<12} {len(group):4d}  "
            f"{_counts(scored, 'success')}  {_counts(group, 'confirmed')}  "
            f"{_paired(scored, 'ada'):>10}  {_paired(scored, 'bo'):>10}"
        )
        if len(scored) < len(group):
            lines.append(
                f"  Predictions scored on {len(scored)}/{len(group)} tasks. "
                "Unresolved interactions excluded from successes and paired comparisons."
            )

    if groups["discovery"]:
        points = []
        for arm in ARMS:
            key = f"{arm.lower()}_points"
            value = mean(float(r[key]) for r in groups["discovery"])
            points.append(f"{arm} {value:.2f}")
        lines.append("Hard Discovery mean points    " + "   ".join(points))
    switches = Counter(r["first_bo_edit"] for r in rows if r["first_bo_edit"])
    sources = Counter(r["selected_from"] for r in rows)
    changed = sum(int(r["changed_vs_ada"]) for r in rows)
    lines.append(
        f"Hybrid switches    {switches.total()}/{len(rows)}   "
        f"Different model from Ada    {changed}/{len(rows)}"
    )
    lines.append(
        f"Hybrid selected    Ada {sources['Ada']}   Bo {sources['Bo']}   fixed {sources['fixed']}"
    )
    if switches:
        lines.append(
            "First Bo edit    "
            + "   ".join(f"#{edit} ({n})" for edit, n in sorted(switches.items()))
        )
    return "\n".join(lines)
