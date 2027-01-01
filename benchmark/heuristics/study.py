"""Audit the frozen Astra Max experiment against the two evaluation panels."""

import csv
from statistics import mean

from .catalog import DRAWS, ROOT, tasks
from .report import contrasts, table
from .scoring import score, summarize
from .session import REFERENCE, load
from .validation import require, validate

TRACKS = ("transfer_correct", "retry_correct", "allocation_hit", "selection_hit")


def ceiling(runs):
    """Identify saturated questions without deleting them or changing the score."""
    warnings = {}
    perfect = []
    for label, group in runs.items():
        summary = group["summary"]
        warnings[label] = [
            k for k in TRACKS if summary[k] is not None and summary[k] >= 0.9
        ]
    for tid in tasks():
        if all(
            draw[tid][k] is True
            for run in runs.values()
            for draw in run["outcomes"]
            for k in TRACKS
        ):
            perfect.append(tid)
    return {"at_least_90_percent": warnings, "all_six_perfect": perfect}


def write_targets(results, path):
    """One row per target, averaging independent draws within each condition."""
    fields = ("target", "family", "mechanism", "transfer", "retry")
    metrics = TRACKS + (
        "transfer_regret",
        "retry_regret",
        "first_regret",
        "search_regret",
        "choice_regret",
        "regret",
        "selection_regret",
    )

    def average(panel, group, key, target):
        values = [row[target][key] for row in panel["runs"][group]["outcomes"]]
        return mean(values) if None not in values else None

    groups = ("cold", "experienced")
    with path.open("x", encoding="utf8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                *fields,
                "all_six_perfect",
                *(f"{g}_{k}" for k in metrics for g in groups),
                "allocation_saved",
                "selection_saved",
                "replication_allocation_saved",
                "replication_selection_saved",
            ]
        )
        for t, (stream, _) in tasks().items():
            ref = results["calibration"]
            sample = ref["runs"]["cold"]["outcomes"][0][t]

            writer.writerow(
                [
                    t,
                    t.split(".")[0],
                    stream,
                    sample["transfer_label"],
                    sample["retry_label"],
                    t in ref["ceiling"]["all_six_perfect"],
                    *(average(ref, g, k, t) for k in metrics for g in groups),
                    *(
                        average(results[n], "cold", k, t)
                        - average(results[n], "experienced", k, t)
                        for n in ("calibration", "replication")
                        for k in ("regret", "selection_regret")
                    ),
                ]
            )


def replay():
    panels = [load(REFERENCE), load(ROOT / "results/replication.json")]
    for i, p in enumerate(panels):
        validate(p, release=i == 0)
    records = load(ROOT / "results/astra.json")
    results = {}
    for title, panel in zip(["calibration", "replication"], panels, strict=True):
        arms = {}
        for group, h in [("cold", 0), ("experienced", 8)]:
            locks = records[group]
            require(
                [r["draw"] for r in locks] == list(range(DRAWS)),
                "Need three independent draws",
            )
            require(
                all(r["count"] == h and r["setting"] == "raw" for r in locks),
                "Wrong history setting",
            )
            rows = [
                score(
                    panels[0], r, replication=None if title == "calibration" else panel
                )
                for r in locks
            ]
            arms[group] = {"summary": summarize(rows), "outcomes": rows, "draws": DRAWS}
        results[title] = {
            "runs": arms,
            "ceiling": ceiling(arms),
            "paired": contrasts(
                arms["cold"]["outcomes"], arms["experienced"]["outcomes"]
            ),
        }
    return results


def _count(rows, key, ids):
    values = [r[t][key] for r in rows for t in ids if r[t][key] is not None]
    return sum(values), len(values)


def _families(arms):
    lines = [
        "| Family | Transfer | Retry | Allocation | Selection | Allocation saved | Selection saved |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for family in sorted({s.split(".")[0] for s in tasks()}) + ["All"]:
        ids = [t for t in tasks() if family == "All" or t.split(".")[0] == family]
        cells = []
        for k in TRACKS:
            pair = []
            for group in ("cold", "experienced"):
                n, d = _count(arms[group]["outcomes"], k, ids)
                flag = "†" if d and n / d >= 0.9 else ""
                pair.append(f"{n}/{d}{flag}")
            cells.append(" → ".join(pair))
        for k in ("regret", "selection_regret"):
            a, b = [
                mean(run[t][k] for run in arms[x]["outcomes"] for t in ids)
                for x in ("cold", "experienced")
            ]
            cells.append(f"{a - b:+.2f}")
        lines.append("| " + family + " | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _details(runs):
    lines = [
        "| Condition | Draw | Transfer | Retry | Allocation | Selection | First idea Brier ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, g in runs.items():
        for i, rows in enumerate(g["outcomes"], 1):
            counts = ["{}/{}".format(*_count([rows], k, tasks())) for k in TRACKS]
            lines.append(
                f"| {name} | {i} | {' | '.join(counts)} | {summarize([rows])['first_brier']:.3f} |"
            )
    return "\n".join(lines)


def _changes(summary):
    lines = [
        "| Regret component | Points saved | 95% interval | Better / tied / worse targets | New misses per draw |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, r in summary.items():
        label = (
            key.replace("_", " ").capitalize()
            if key != "regret"
            else "Allocation total"
        )
        lines.append(
            f"| {label} | {r['saved']:+.2f} | {r['lo']:+.2f} to {r['hi']:+.2f} | "
            f"{r['better']} / {56 - r['better'] - r['worse']} / {r['worse']} | {r['new_misses']:.1f} |"
        )
    return "\n".join(lines)


def _diagnostics(runs):
    lines = [
        "| Condition | Both transfer directions | Both retry directions | Repeated a failure | Missed a good retry | Allocation exact | Selection exact |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, arm in runs.items():
        summary = arm["summary"]
        vals = [
            f"{summary[k]:.1%}" if summary[k] is not None else "unresolved"
            for k in (
                "both_correct",
                "retry_both_correct",
                "repeat_failure",
                "missed_retry",
                "allocation_exact",
                "selection_exact",
            )
        ]
        lines.append(f"| {label} | {' | '.join(vals)} |")

    lines.extend(
        [
            "",
            "| Condition | Transfer Brier ↓ | Retry Brier ↓ | Found by slot 2 | Slots if found | Overrides | Harmful overrides |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for label, arm in runs.items():
        summary = arm["summary"]
        overrides, eligible = _count(arm["outcomes"], "override", tasks())
        harms, replaced = _count(arm["outcomes"], "harmful_override", tasks())
        lines.append(
            f"| {label} | {summary['transfer_brier']:.3f} | {summary['retry_brier']:.3f} | "
            f"{summary['found']:.1%} | {summary['slots_if_found']:.2f} | "
            f"{overrides}/{eligible} | {harms}/{replaced} |"
        )
    return "\n".join(lines)


def render(results):
    lines = [
        "# Astra Max on Heuristic Learning",
        "[Guide](../README.md) · [Scoring](../PROTOCOL.md) · [Plan](plan.md) · [Participant instructions](participant.md) · [Six locked submissions](astra.json)",
        "Three independent GPT-6.3 Astra draws at maximum reasoning per condition, 56 targets each. Cold received zero source experiments, experienced received eight. Each condition used fresh researcher contexts. Both groups had the same target observations, edit limits and validation feedback for identical actions. One earlier rehearsal is excluded. No private scores were returned to the participants.",
        "Transfer and retry are pre-edit directional accuracies. Allocation and selection hits require the same chosen arm to be within the practical margin of the best on both workloads. Lower regret is better. A positive saving favors experience. Percentages count repeated decisions. Intervals resample the 14 streams after averaging draws for each target.",
        "The tables show cold → experienced. A dagger marks an accuracy or hit rate of at least 90%. A family includes eight targets from only two streams. Treat these splits as descriptive. The replication reuses the decisions with two new private workloads and fresh training randomness. It is a stability check on the same problems.",
    ]
    for name, result in results.items():
        runs = result["runs"]
        lines += [
            "## " + name.title(),
            table(runs),
            _details(runs),
            _families(runs),
            _changes(result["paired"]),
        ]
        lines.append(_diagnostics(runs))
        perfect = result["ceiling"]["all_six_perfect"]
        lines.append(
            f"All six researchers got all four decisions right on {len(perfect)} of 56 targets. "
            "This descriptive check identifies easy targets for a future revision. All targets remain in the reported scores."
        )
    lines += [
        "## What experience changed",
        "The main improvement was finding better candidates. Experience lowered regret after the first experiment and reduced misses after two experiments. The final choice among tested candidates gave back some of those savings. The interval for total allocation savings includes zero on both panels. Selecting from the common shortlist separately improved on both panels.",
        "Retry crossed the 90% warning with experience in all three draws. The change came from recognizing when to try again. The harmful retry rate stayed the same. Keep the original accuracy visible. For a harder diagnostic, require correct decisions on two populations where the same edit has opposite effects. This check uses all 55 transfer pairs and 56 retry pairs per draw. The retry version was added after inspecting the ceiling. Pairs share targets and do not supply independent replicates.",
        "## Interpretation and limits",
        "Better and worse compare each target’s mean regret across the three draws. New misses count previous successes lost per draw. A search miss means no practical choice was tested, while a choice miss refers to the locked allocation. Retry error rates use the appropriate supported failure or recovery subset. Small and unresolved contrasts are excluded from directional accuracy for every researcher. Brier scores measure squared probability error. Slots count the starter as zero and average within each reached target. Harmful overrides count decisions that lost to the validation leader by more than the margin on both private workloads.",
        "The policies can use Python to analyze the supplied evidence. All 56 decisions in a draw share a researcher context. The final-selection input has its own validation data. Researchers were instructed to use that packet alone. Context isolation and restrictions on outside lookups relied on instructions in a shared workspace. This is a pilot with controlled simulations. Generalization to production data remains untested.",
        "Run `python -m benchmark.heuristics astra` from the checkout to replay all results without a model call.",
    ]
    return "\n\n".join(lines) + "\n"
