"""Verify public decisions, the historical Max proposal, paper identity and sensitivity."""

import hashlib
import json
from functools import partial
from pathlib import Path
from statistics import mean

from ..authored_ranked.verify import check, match, table, verify_tables

ROOT = Path(__file__).resolve().parent
EPS = 1e-12
LIBRARY = ROOT.parents[2] / "research_memory" / "data" / "mechanisms.json"
PIN = "66f44ad1bcc9b36166dc900caa8cfbc589d6e108cd98e38928c805baafd35b48"


def verify(root=ROOT):
    load = partial(table, root=root)
    gain = verify_tables(load, tie_tolerance=EPS)
    ids = load("tasks", "task")
    omit = load("omit", "omitted")
    families = load("families", "group")
    history = table("attempts", "task draw arm edit")
    runs = load("attempts", "task draw arm edit")
    pairs = load("paired", "task draw")
    backups = load("backup", "task draw")
    designs = load("decisions", "task draw arm")
    evidence = load("evidence", "task draw record")
    with LIBRARY.open(encoding="utf-8") as f:
        records = {r["id"]: r for r in json.load(f)}
    body = json.dumps(
        records, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    check(hashlib.sha256(body.encode()).hexdigest() == PIN, "Changed source records")
    check(
        set(omit) == set(ids) and len(evidence) == 84,
        "Incomplete evidence or omissions",
    )
    for t, d in pairs:
        backup = backups[t, d]
        base = history[t, d, "N", "6"]
        check(base["program"] == backup["program"], "Independent Max proposal changed")
        match(backup["raw"], base["score"])
        prior = {}
        for a in "NK":
            for j in "012345":
                check(
                    history[t, d, "N", j]["program"] == runs[t, d, a, j]["program"],
                    "Changed prior program",
                )
                for k in ("seed_1", "seed_2"):
                    match(history[t, d, "N", j][k], runs[t, d, a, j][k])
            (prior[a],) = [
                history[t, d, a, j]
                for j in "0123456"
                if history[t, d, a, j]["selected"] == "1"
            ]
            match(prior[a]["score"], pairs[t, d][a + "_previous"])
        match(prior["N"]["score"], backup["locked"])
        match(
            pairs[t, d]["N_vs_backup"],
            float(pairs[t, d]["N"]) - float(backup["locked"]),
        )
        (new,) = [
            runs[t, d, "K", j]
            for j in "0123456"
            if runs[t, d, "K", j]["selected"] == "1"
        ]
        match(
            pairs[t, d]["both_up_vs_backup"],
            int(
                all(
                    float(new[key]) > float(prior["N"][key])
                    for key in ("seed_1", "seed_2")
                )
            ),
        )
        rows = [r for (task, draw, _), r in evidence.items() if (t, d) == (task, draw)]
        design = designs[t, d, "K"]
        check(
            len(rows) == int(design["pair_count"]) == 2
            and len({r["url"] for r in rows}) == 2
            and len({r["operator"] for r in rows}) == 2,
            "Expected two papers",
        )
        for r in rows:
            record = records.get(r["record"], {})
            check(
                record.get("basis") == "paper"
                and record["family"] == r["family"] == t.split(".")[1]
                and all(
                    r[k] == record[k]
                    for k in (
                        "title",
                        "url",
                        "locator",
                        "operator",
                        "topic",
                        "risk",
                        "control",
                    )
                ),
                "Source record mismatch",
            )
            picked = r["record"] == design["mechanism"]
            match(r["selected"], int(picked))
            match(r["trained"], int(picked and design["choice"] != "backup"))
            if picked:
                check(
                    design["link"] == design["source_url"] == r["url"]
                    and design["locator"] == r["locator"]
                    and design["paper"] == design["source_title"] == r["title"],
                    "Mismatched citation",
                )
        check(
            sum(int(r["selected"]) for r in rows) == int(bool(design["operator_sha"])),
            "Wrong number of implemented records",
        )
    for key, line in omit.items():
        others = [v for t, v in ids.items() if t != key]
        for field in (
            "N",
            "K",
            "gain",
            "backup",
            "vs_backup",
            "K_delta",
            "N_delta",
            "K_previous",
            "N_previous",
            "vs_previous_N",
            "N_vs_backup",
            "through5",
        ):
            match(line[field], mean(float(x[field]) for x in others))
        for col, lo, hi in (
            ("wins", EPS, float("inf")),
            ("losses", -float("inf"), -EPS),
        ):
            match(line[col], sum(lo < float(x["gain"]) < hi for x in others))
        match(line["ties"], 13 - int(line["wins"]) - int(line["losses"]))
    n = sum(abs(float(r["gain"])) > EPS for r in ids.values())
    advance = n >= 9 and all(
        float(r[k]) > 0
        for r in [*families.values(), *omit.values()]
        for k in ("gain", "vs_backup")
    )
    return gain, advance


def veto_ceiling(root=ROOT):
    """Hindsight for reverting selected changes only. Never used by the agent."""
    paired = table("paired", "task draw", root=root)
    check(len(paired) == 42, "Incomplete paired paths")
    return mean(max(float(r["K"]), float(r["backup"])) for r in paired.values())


if __name__ == "__main__":
    diff, passed = verify()
    print(f"Hindsight veto on selected paths only = {veto_ceiling():.8f}")
    print(
        f"Verified 42 pairs and 14 omissions. Memory minus independent {diff:+.8f}. Advance = {passed}."
    )
