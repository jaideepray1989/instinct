"""Check the public routing ledger and rebuild its paired comparisons."""

import argparse
import csv
import re
from itertools import product
from pathlib import Path
from statistics import mean

from benchmark.autoresearch.spec import PROTOCOL

from ..authored_ranked.verify import check, match, table

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT.parent / "contrast_ranked"
MENUS = ROOT.parent / "agreement"
MODES = ("fixed", "adaptive")
EPS = 1e-12
OUTCOME_FIELDS = [
    "task",
    "family",
    "draw",
    "arm",
    "mode",
    "component",
    "rank",
    "record",
    "source",
    "params",
    "buffers",
    "seed_1",
    "seed_2",
    "edit",
    "retained_1",
    "retained_2",
    "seconds",
    "error",
]
SCORES = ["max", "N_vote", "K_vote", "N_fixed", "K_fixed", "N_adaptive", "K_adaptive"]
CONTRASTS = {
    "adaptive_gap": ("K_adaptive", "N_adaptive"),
    "fixed_gap": ("K_fixed", "N_fixed"),
    "vote_gap": ("K_vote", "N_vote"),
    "K_vs_max": ("K_adaptive", "max"),
    "K_vs_N_vote": ("K_adaptive", "N_vote"),
    "K_vs_K_vote": ("K_adaptive", "K_vote"),
    "K_vs_fixed": ("K_adaptive", "K_fixed"),
    "N_vs_fixed": ("N_adaptive", "N_fixed"),
    "N_vs_max": ("N_adaptive", "max"),
    "N_vs_N_vote": ("N_adaptive", "N_vote"),
}


def _seeds(row, columns=("seed_1", "seed_2")):
    scores = tuple(float(row[k]) for k in columns)
    check(all(0 <= x <= 1 for x in scores), "Invalid validation NDCG")
    return scores


def _prefix(backup, attempts):
    """Recover the best common edit through five, including the starter."""
    t, d = backup["task"], backup["draw"]
    prior = [attempts[t, d, "N", j] for j in "012345"]
    for r in prior:
        other = attempts[t, d, "K", r["edit"]]
        check(
            all(r[k] == other[k] for k in ("program", "seed_1", "seed_2", "score")),
            "Mismatched initial edits",
        )
        match(r["score"], mean(_seeds(r)))
    best = max(float(r["score"]) for r in prior)
    match(backup["base"], best)
    seeds = _seeds(backup, ("seed_one", "seed_two"))
    # If Max retained an earlier edit, the archived lock resolves exact ties.
    winners = [
        r["edit"]
        for r in prior
        if float(r["score"]) == best
        and _seeds(r) == seeds
        and backup["edit"] in ("6", r["edit"])
    ]
    check(len(winners) == 1, "Missing or ambiguous through-five winner")
    return winners[0], seeds


def _selected(row, prior):
    """Check one lock, allowing either eligible model at an exact score tie."""
    edit, seeds = prior
    if row["error"]:
        check(
            row["error"].startswith("TimeoutError:")
            and not any(row[k] for k in ("seed_1", "seed_2", "seconds")),
            "Unexpected failure or partial measurement",
        )
    else:
        raw = _seeds(row)
        if "seconds" in row:
            check(0 < float(row["seconds"]) < float("inf"), "Invalid CPU cost")
        gain = mean(raw) - mean(seeds)
        if gain > 0 or (gain == 0 and row["edit"] == "6"):
            edit, seeds = "6", raw
    check(row["edit"] == edit, "Wrong selected edit")
    check(_seeds(row, ("retained_1", "retained_2")) == seeds, "Wrong retained seeds")
    return mean(seeds)


def _menu(items, backup, prior):
    items.sort(key=lambda r: int(r["rank"]))
    forms = {r["form"] for r in items}
    check(
        forms in ({"backup"}, {"backup", "direct", "residual"})
        and len(items) == len(forms),
        "Incomplete menu",
    )
    for i, r in enumerate(items, 1):
        check(r["rank"] == str(i) and r["vote"] == str(int(i == 1)), "Invalid vote")
        check(
            bool(r["mechanism"]) == (r["arm"] == "K" and r["form"] != "backup"),
            "Invalid paper attribution",
        )
        match(r["raw"], mean(_seeds(r)))
        match(r["retained"], _selected(r, prior))
        if r["form"] == "backup":
            check(
                r["program"] == backup["program"] and r["edit"] == backup["edit"],
                "Changed original Max proposal or selected edit",
            )
            match(r["raw"], backup["raw"])
            match(r["retained"], backup["locked"])
            for seed, suffix in zip(_seeds(r), ("one", "two"), strict=True):
                match(
                    seed,
                    float(backup["seed_" + suffix]) + float(backup["delta_" + suffix]),
                )
    partner = next((r for r in items if r["form"] != "backup"), items[0])
    return items[0], partner


def _check_models(fixed, adaptive, partner):
    for r in (fixed, adaptive):
        check(
            r["family"] == partner["family"] == r["task"].split(".")[1]
            and r["component"] == partner["form"]
            and r["rank"] == partner["rank"]
            and r["record"] == partner["mechanism"],
            "Wrong family, role, rank or paper",
        )
        check(re.fullmatch("[0-9a-f]{64}", r["source"]), "Invalid program SHA-256")
        params, buffers = int(r["params"]), int(r["buffers"])
        check(
            params > 0 and buffers >= 0 and params + buffers <= PROTOCOL.max_elements,
            "Invalid model size",
        )
    if partner["form"] == "backup":
        check(
            all(fixed[k] == adaptive[k] for k in OUTCOME_FIELDS if k != "mode")
            and fixed["source"] == partner["program"]
            and _seeds(fixed) == _seeds(partner)
            and fixed["edit"] == partner["edit"],
            "Changed fallback",
        )
    else:
        # Two biases and two sets of feature weights, plus GR event attention.
        extra = 12 if fixed["family"] == "dnn" else 20
        check(
            int(adaptive["params"]) - int(fixed["params"]) == extra
            and adaptive["buffers"] == fixed["buffers"]
            and adaptive["source"] != fixed["source"],
            "Mismatched fixed and adaptive models",
        )


def _summary(label, rows):
    result = {**label, **{k: mean(r[k] for r in rows) for k in [*SCORES, *CONTRASTS]}}
    for k in CONTRASTS:
        wins = sum(r[k] > EPS for r in rows)
        losses = sum(r[k] < -EPS for r in rows)
        result[k + "_wtl"] = f"{wins}/{len(rows) - wins - losses}/{losses}"
    return result


def calculate(root=ROOT):
    """Join each model to its pre-existing vote and score every paired path."""
    backup = table("backup", "task draw", ARCHIVE)
    attempts = table("attempts", "task draw arm edit", ARCHIVE)
    options = table("options", "task draw arm label", MENUS)
    outcomes = table("outcomes", "task draw arm mode", root)
    tasks = sorted({t for t, d in backup})
    check(
        len(tasks) == 14
        and all(
            sum(t.startswith(f"discovery.{f}.") for t in tasks) == 7
            for f in ("dnn", "gr")
        )
        and set(backup) == set(product(tasks, "123"))
        and len(options) == 250
        and {key[:3] for key in options} == set(product(tasks, "123", "NK"))
        and set(outcomes) == set(product(tasks, "123", "NK", MODES)),
        "Changed tasks, draws, authors or modes",
    )
    check(
        all(
            list(r) == OUTCOME_FIELDS and None not in r.values()
            for r in outcomes.values()
        ),
        "Changed outcome columns",
    )
    # The 83 distinct component pairs each have two new implementations.
    programs = {r["program"] for r in options.values()}
    mixtures = {r["source"] for r in outcomes.values() if r["component"] != "backup"}
    check(
        len(mixtures) == 166 and mixtures.isdisjoint(programs), "Reused mixture program"
    )
    pairs = []
    for t, d in sorted(backup):
        base = backup[t, d]
        prior = _prefix(base, attempts)
        scores = {"max": float(base["locked"])}
        for arm in "NK":
            items = [r for key, r in options.items() if key[:3] == (t, d, arm)]
            vote, partner = _menu(items, base, prior)
            scores[arm + "_vote"] = float(vote["retained"])
            models = [outcomes[t, d, arm, m] for m in MODES]
            _check_models(*models, partner)
            for row in models:
                scores[arm + "_" + row["mode"]] = _selected(row, prior)
        pairs.append(
            {
                "task": t,
                "family": t.split(".")[1],
                "draw": d,
                **{k: scores[k] for k in SCORES},
                **{k: scores[a] - scores[b] for k, (a, b) in CONTRASTS.items()},
            }
        )
    means = [
        _summary(
            {"task": t, "family": t.split(".")[1]}, [r for r in pairs if r["task"] == t]
        )
        for t in tasks
    ]
    groups = [
        _summary({"group": g}, [r for r in means if g in ("all", r["family"])])
        for g in ("all", "dnn", "gr")
    ] + [
        _summary({"group": "draw" + d}, [r for r in pairs if r["draw"] == d])
        for d in "123"
    ]
    omit = [
        _summary({"omitted": t}, [r for r in means if r["task"] != t]) for t in tasks
    ]
    return {"pairs": pairs, "tasks": means, "groups": groups, "omit": omit}


def advance(results):
    """Apply only the comparisons declared for the development panel."""
    required = ("adaptive_gap", "K_vs_max", "K_vs_N_vote", "K_vs_K_vote", "K_vs_fixed")
    return (
        sum(abs(r["adaptive_gap"]) > EPS for r in results["tasks"]) >= 9
        and all(
            r[k] > EPS
            for r in results["groups"]
            if r["group"] in ("all", "dnn", "gr")
            for k in required
        )
        and all(r["adaptive_gap"] > EPS for r in results["omit"])
    )


def write(destination=ROOT, root=ROOT):
    for name, rows in calculate(root).items():
        with (destination / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def verify(root=ROOT):
    results = calculate(root)
    for name, rows in results.items():
        with (root / f"{name}.csv").open(encoding="utf-8", newline="") as f:
            data = csv.reader(f)
            check(next(data, None) == list(rows[0]), f"Changed {name} columns")
            for line, expected in enumerate(rows, 2):
                check(
                    next(data, None) == list(map(str, expected.values())),
                    f"Changed {name} row {line}",
                )
            check(next(data, None) is None, f"Extra {name} row")
    return results["groups"][0]["adaptive_gap"], advance(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="Regenerate all four summary tables"
    )
    if parser.parse_args().write:
        write()
    diff, passed = verify()
    print(
        f"Verified 168 outcomes and 42 pairs. Adaptive K minus N {diff:+.8f}. Advance = {passed}."
    )
