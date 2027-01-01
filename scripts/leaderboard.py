"""Rebuild the architecture and memory leaderboard tables from published measurements."""

import argparse
import json
from pathlib import Path
from statistics import mean

from benchmark.autoresearch import catalog, results_card
from scripts import scorecard, unified_scorecard, utility_scorecard

PAGE = Path(__file__).resolve().parents[1] / "LEADERBOARD.md"
LABELS = {
    "plain": "Plain Max",
    "evidence": "Evidence gate",
    "contextual": "Contextual utility",
    "unified": "Unified selection",
    "uncertainty": "Unified with uncertainty",
    "exploration": "Unified with exploration",
    "global": "Global utility",
    "explore": "Contextual with exploration",
    "shuffled": "Shuffled utility",
    "independent": "Independent generation",
    "complementary": "Complementary generation",
}


def check_summary(directory, computed):
    expected = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    if directory == scorecard.DATA:
        # The standard-library scorecard omits the bootstrap intervals.
        for section in expected.values():
            for pair in section["complementary_vs"].values():
                del pair["ci95"]
    if computed != expected:
        raise ValueError(f"{directory.name} differs from the published scorecard")


def table(discovery, plans):
    """Rank by unrounded confirmations alone, retaining study order within ties."""
    lines = [
        (
            "| Rank | Policy | Confirmed / 50 | Supported / 50 | Mean points "
            "| Five / 175 | Up to six / 175 | Extras / 175 |"
        ),
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    ranks = {}
    ordered = sorted(discovery, key=lambda p: discovery[p]["confirmed"], reverse=True)
    for position, policy in enumerate(ordered, 1):
        d = discovery[policy]
        rank = ranks.setdefault(d["confirmed"], position)
        fixed, expanded, extras = plans[policy]
        lines.append(
            f"| {rank} | {LABELS[policy]} | {d['confirmed']:g} | {d['supported']:g} "
            f"| {d['points']:.3f} | {fixed:g} | {expanded:g} | {extras:g} |"
        )
    return "\n".join(lines)


def architecture(card):
    """Show the matched sample size even when forecasts cannot be resolved."""
    report = results_card.summary(card)
    names = card["plan"]["agents"]
    totals = report["overall"]
    if (
        names != ["Ada", "Bo", "Hybrid"]
        or card["results"].keys() != catalog.read()["tasks"].keys()
    ):
        raise ValueError(
            "Leaderboard requires all tasks and all three scripted controls"
        )
    lines = [
        "| Researcher | Successes / scored | Confirmed gains | Supported gains | Invalid edits | Mean Discovery points |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in names:
        row = totals["agents"][name]
        lines.append(
            f"| {name} | {row['success']} / {totals['resolved']} | {row['confirmed']} "
            f"| {row['supported']} | {row['invalid']} | {row['discovery_points']:.2f} |"
        )
    for section, heading in (("suite", "Suite"), ("family", "Architecture family")):
        lines.extend(
            [
                "",
                f"| {heading} | Scored / assigned | Ada | Bo | Hybrid | Hybrid vs Ada W/T/L | Hybrid vs Bo W/T/L |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        groups = report[section]
        pairs = groups.items() if section == "suite" else sorted(groups.items())
        for key, g in [*pairs, ("Overall", totals)]:
            cells = [key, f"{g['resolved']} / {g['assigned']}"]
            cells.extend(str(g["agents"][agent]["success"]) for agent in names)
            for other in ("Ada", "Bo"):
                comp = g["comparisons"][f"Hybrid vs {other}"]
                cells.append(f"{comp['wins']}/{comp['ties']}/{comp['losses']}")
            lines.append("| " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "| Paired difference | Wins | Ties | Losses | Difference in success rate (pp) | Sign test p |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for label, comparison in totals["comparisons"].items():
        p = comparison["sign_p"]
        display = "—" if p is None else f"{p:.3g}"
        lines.append(
            f"| {label} | {comparison['wins']} | {comparison['ties']} | "
            f"{comparison['losses']} | {comparison['delta_pp']:+.2f} | {display} |"
        )
    lines.extend(["", f"Result SHA-256 `{card['sha256']}`"])
    return "\n".join(lines)


def tables():
    unified = unified_scorecard.summarize()
    check_summary(unified_scorecard.ROOT, unified)
    utility = utility_scorecard.summarize()
    check_summary(utility_scorecard.ROOT, utility)
    complementary = scorecard.scorecard()
    check_summary(scorecard.DATA, complementary)

    # Only unified selection allows a reserve to displace the fifth draft.
    return {
        "architecture": architecture(results_card.read(results_card.FULL)),
        "unified": table(
            unified["policies"],
            {
                p: (s["fixed5"], s["expanded"], s["extras"])
                for p, s in unified["policies"].items()
            },
        ),
        "utility": table(
            utility["policies"],
            {
                p: (utility["top5"], mean(s["plans_by_order"]), s["extras"])
                for p, s in utility["policies"].items()
            },
        ),
        "complementary": table(
            complementary["discovery"]["policies"],
            {
                p: (s["win5"], s["expanded"], s["appended"])
                for p, s in complementary["plans"]["policies"].items()
            },
        ),
    }


def refresh(page, studies):
    for name, body in studies.items():
        start, end = f"<!-- {name} -->", f"<!-- /{name} -->"
        if (
            page.count(start) != 1
            or page.count(end) != 1
            or page.index(start) > page.index(end)
        ):
            raise ValueError(f"Invalid leaderboard markers for {name}")
        before, after = page.partition(start)[0], page.partition(end)[2]
        page = f"{before}{start}\n\n{body}\n\n{end}{after}"
    return page


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check", action="store_true", help="Fail if the tables are stale"
    )
    mode.add_argument("--write", action="store_true", help="Refresh LEADERBOARD.md")
    args = parser.parse_args()
    page = PAGE.read_text(encoding="utf-8")
    rebuilt = refresh(page, tables())
    if args.check:
        if rebuilt != page:
            raise SystemExit(
                "Stale LEADERBOARD.md. Run python -m scripts.leaderboard --write"
            )
        print(
            "Verified architecture and memory tables against the published measurements."
        )
    elif args.write:
        PAGE.write_text(rebuilt, encoding="utf-8")
    else:
        print(rebuilt, end="")


if __name__ == "__main__":
    main()
