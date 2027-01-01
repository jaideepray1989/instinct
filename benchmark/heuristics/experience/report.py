"""Markdown tables for the heuristic memory comparison."""

from statistics import mean

from ..catalog import tasks
from ..report import table
from .audit import COMPARISONS, NAMES, gains, trials


def stages(runs):
    lines = [
        "| Policy | Both transfer directions | Both retry directions | Harmful retries | Missed useful retries | Available after 2 | Kept | Passed over |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in NAMES:
        summary = runs[name]["summary"]
        rates = [
            f"{summary[k]:.1%}"
            for k in (
                "both_correct",
                "retry_both_correct",
                "repeat_failure",
                "missed_retry",
            )
        ]
        observed = trials(runs, name)
        n = len(observed)
        found = sum(r["found"] for r in observed)
        kept = sum(r["allocation_hit"] for r in observed)
        lines.append(
            f"| {name} | {' | '.join(rates)} | {found}/{n} | {kept}/{n} | {found - kept} |"
        )
    return "\n".join(lines)


def intervals(result):
    lines = [
        "| Policy vs reference | Allocation saved | 95% interval | Better / tied / worse targets | Selection saved | 95% interval |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for ref, new in COMPARISONS:
        paired = result["paired"][f"{new}-{ref}"]
        a, b = paired["regret"], paired["selection_regret"]
        wins, losses = a["better"], a["worse"]
        lines.append(
            f"| {new} vs {ref} | {a['saved']:+.2f} | {a['lo']:+.2f} to {a['hi']:+.2f} | "
            f"{wins} / {len(tasks()) - wins - losses} / {losses} | {b['saved']:+.2f} | {b['lo']:+.2f} to {b['hi']:+.2f} |"
        )
    return "\n".join(lines)


def families(runs):
    lines = [
        "| Family | Cold hits | Raw hits | Rules hits | Reflection hits | Ranked hits | Rules vs raw | Reflection vs raw | Ranked vs raw | Ranked vs reflection |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for family in sorted({k.split(".")[0] for k in tasks()}) + ["All"]:
        keys = [t for t in tasks() if family == "All" or t.split(".")[0] == family]
        cells = []
        for name in NAMES:
            rows = trials(runs, name, keys)
            cells.append(f"{sum(r['allocation_hit'] for r in rows)}/{len(rows)}")
        cells += [
            f"{gains(runs, ref, new, keys):+.2f}"
            for ref, new in (
                ("raw", "rules"),
                ("raw", "reflection"),
                ("raw", "ranked"),
                ("reflection", "ranked"),
            )
        ]
        lines.append(f"| {family} | {' | '.join(cells)} |")
    return "\n".join(lines)


def changes(runs, ranking):
    lines = [
        "| Second experiment | Decisions | New hits | Lost hits | Lower / equal / higher regret | Points saved per decision |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for action in ("kept", "abstained", "repeat", "alternative", "all"):
        pairs = [
            (runs["reflection"]["outcomes"][i][t], runs["ranked"]["outcomes"][i][t])
            for i, draw in enumerate(ranking)
            for t, row in draw.items()
            if action in ("all", row["action"])
        ]
        if not pairs:
            continue
        won = sum(b["allocation_hit"] and not a["allocation_hit"] for a, b in pairs)
        lost = sum(a["allocation_hit"] and not b["allocation_hit"] for a, b in pairs)
        diffs = [a["regret"] - b["regret"] for a, b in pairs]
        pos = sum(d > 1e-8 for d in diffs)
        neg = sum(d < -1e-8 for d in diffs)
        lines.append(
            f"| {action} | {len(pairs)} | {won} | {lost} | {pos} / {len(pairs) - pos - neg} / {neg} | {mean(diffs):+.2f} |"
        )
    return "\n".join(lines)


def draws(runs):
    lines = [
        "| Condition | Draw | Transfer | Retry | Allocation | Selection | Allocation regret ↓ | Selection regret ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in NAMES:
        for i, row in enumerate(runs[name]["outcomes"], 1):
            counts = [
                f"{sum(r[k] for r in row.values())}/{len(row)}"
                for k in (
                    "transfer_correct",
                    "retry_correct",
                    "allocation_hit",
                    "selection_hit",
                )
            ]
            values = [
                f"{mean(r[k] for r in row.values()):.2f}"
                for k in ("regret", "selection_regret")
            ]
            lines.append(f"| {name} | {i} | {' | '.join(counts + values)} |")
    return "\n".join(lines)


def render(result):
    lines = [
        "# Extracted experimental memory on 56 architecture problems",
        "[Method and replay](README.md) · [Frozen plan](plan.md) · [New responses](decisions.json) · [Original controls](../results/README.md)",
        "Each row covers 56 targets and three draws of GPT-6.3 Astra at maximum reasoning. Each target allows two probes. Cold and raw replay the original sessions. Rules summarizes the same eight earlier populations into three conditional rules. Reflection applies these to the current drafts. Ranked reconsiders only the second experiment. It inherits the first experiment, forecasts and independent selection from Reflection.",
        "Transfer and retry are direction accuracies. A practical hit requires a design within the margin of the best on both private workloads. Lower regret is better. The main comparison is allocation regret saved by ranking relative to reflection.",
    ]
    for title, key in (
        ("Primary panel", "calibration"),
        ("Fresh private refits", "replication"),
    ):
        section = result[key]
        runs = section["runs"]
        lines.extend(
            [
                f"## {title}",
                table(runs),
                "The reversal checks require both directions of a matched change to be correct. Available counts decisions with at least one practical hit among the starter and the tested designs. Passed over counts those where a different design was chosen and missed.",
                stages(runs),
                "### Allocation by family",
                "The first five columns after family are practical hits. The last four give mean regret points saved. A positive number favors the first policy in the column heading. Each family has only two streams.",
                families(runs),
                "### Paired estimates",
                "Wins and losses use mean regret within a target across three draws. Intervals resample all four targets in a stream together, with 5,000 draws of 14 streams. These are exploratory intervals without a multiplicity correction.",
                intervals(section),
                "### What the reviewer changed",
                "Repeat means the reviewer switched to another measurement of the first design. Alternative means it switched to an edit proposed from memory. Unchanged second experiments retain their original lock. The reviewer selects among tested designs if the second experiment changes.",
                changes(runs, result["ranking"]),
                "### Individual draws",
                draws(runs),
            ]
        )
    lines += [
        "## Interpretation boundaries",
        "The second panel tests the same locked choices with new samples and training seeds. It supplies no new researcher decisions. The agents shared a budget of two training experiments. The new policies add drafting steps, and ranking adds an independent reviewer. Model inference costs differ.",
        "Each research session covered a batch of 56 problems with instructions to keep targets independent and isolate the selection packet. Filesystem and context separation relied on instructions. These are controlled simulated populations. Previous pilot results were available to the designer. No result from this follow-up was used to tune the policies.",
    ]
    return "\n\n".join(lines) + "\n"


def catalog_page(panel):
    """Summarize the measured thresholds without copying any prior score table."""
    from .. import protocol
    from ..catalog import STREAMS
    from .agent import library, scope

    rows = protocol.packet(panel, protocol.start(panel, 8))["rows"]
    bank = library(rows.values())
    used = set()
    counts = [item["loo"] for entries in bank.values() for item in entries]
    lines = [
        "# Conditional architecture rules",
        "[Comparison](RESULTS.md) · [Methods](README.md)",
        f"The {len(counts)} rules got {sum(counts)}/{8 * len(counts)} source directions correct in leave-one-out tests ({mean(counts) / 8:.1%}). Each prediction concerns the average effect across the four partner contexts. Target performance is measured separately.",
        "For each bit subtract the off cue from the on cue. Compare that difference to the fitted cut. Each cell shows the number of earlier populations that favored the edit and the mean effect in percent of the local performance range. Positive favors on. The agent also sees a separate effect for each setting of the two other switches. A cut is specific to this simulator.",
    ]
    for code, t in protocol.codes(0).items():
        desc = STREAMS[t.split(".")[1]]
        row = rows[code]
        key = scope(row)
        if key in used:
            continue
        used.add(key)
        block = [
            "| Edit | Cut | At or below cut | Above cut | Leave-one-out |",
            "|---|---:|---:|---:|---:|",
        ]
        for item in bank[key]:
            cells = [
                f"{b['on_wins']}/{b['sources']} · {b['gain']:+.2f}"
                for b in item["branches"]
            ]
            if len(cells) == 1:
                cells.append("—")
            block.append(
                f"| {row['axes'][item['bit'] - 1]} | {item['cut']} | {' | '.join(cells)} | {item['loo']}/8 |"
            )
        lines.extend(
            [
                f"## {desc.family.upper()} · {desc.title}",
                row["problem"],
                "\n".join(block),
            ]
        )
    return "\n\n".join(lines) + "\n"
