"""Validate paired result files and rebuild comparisons with the standard library."""

import json
import math
import re
from itertools import combinations
from pathlib import Path
from statistics import mean

from . import catalog

FORMAT = "instinct.paired/1"
EXAMPLE = Path(__file__).with_name("results") / "paired-sample.json"
FULL = EXAMPLE.with_name("paired.json")
ARMS = {"base", "A", "B", "AB"}
FIELDS = {
    "lock",
    "selected",
    "reference",
    "invalid",
    "validation",
    "workloads",
    "success",
    "confirmed",
    "supported",
    "points",
}
EXTRA = {"diagnosis": {"prediction", "adapter"}, "interactions": {"prediction", "arm"}}


def _require(condition, error):
    if not condition:
        raise ValueError(error)


def _hash(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value)


def _scores(values, count):
    return (
        isinstance(values, list)
        and len(values) == count
        and all(type(x) in (int, float) and math.isfinite(x) for x in values)
    )


def _row(key, spec, row):
    suite = key.split(".")[0]
    _require(
        row.keys() == FIELDS | EXTRA.get(suite, set()) and _hash(row["lock"]),
        f"Invalid fields or lock for {key}",
    )
    v = row["validation"]
    prefix = spec["prefix"]
    total = prefix + spec["edits"]
    pick, ref = row["selected"], row["reference"]
    _require(
        len(v) == total
        and all(v[:prefix])
        and type(pick) is int
        and 1 <= pick <= total
        and v[pick - 1]
        and type(ref) is int
        and 1 <= ref <= prefix
        and (suite == "plateau" or ref == prefix)
        and type(row["invalid"]) is int
        and row["invalid"] == v.count(None),
        f"Invalid budget, selection or reference for {key}",
    )
    seen = set()
    for trial in v:
        if trial is not None:
            design = trial["design"]
            if suite == "discovery":
                identity = design
                _require(
                    _hash(identity), f"Expected a Discovery design digest for {key}"
                )
            else:
                _require(
                    isinstance(design, dict)
                    and design
                    and all(
                        isinstance(val, str) and 0 < len(val) <= 80
                        for val in [*design, *design.values()]
                    ),
                    f"Invalid architecture settings for {key}",
                )
                identity = catalog.digest({"config": design})
            _require(identity not in seen, f"Repeated measured design for {key}")
            seen.add(identity)
            _require(
                trial.keys() == {"scores", "elements", "design"}
                and _scores(trial["scores"], 2)
                and type(trial["elements"]) is int
                and trial["elements"] > 0,
                f"Invalid validation measurements for {key}",
            )
    columns = {"starter", "selected"}
    if suite == "discovery":
        columns = {"reference", "selected"}
        _require(
            pick >= 2
            and any(v[2:])
            and _scores([row["points"]], 1)
            and -100 <= row["points"] <= 100,
            f"Invalid Discovery score for {key}",
        )
    elif suite == "plateau":
        columns.add("reference")
    elif suite == "interactions":
        columns = ARMS
        _require(
            row["arm"] in ARMS
            and (row["arm"] == "base") == (pick == ref)
            and not row["invalid"]
            and row["prediction"] in ("synergy", "antagonism", "additive"),
            f"Invalid factorial design for {key}",
        )
    elif suite == "diagnosis":
        _require(
            any(v[1:])
            and v[pick - 1]["design"] == {"adapter": row["adapter"]}
            and all(isinstance(row[k], str) and row[k] for k in EXTRA[suite]),
            f"Invalid diagnosis for {key}",
        )
    _require(
        len(row["workloads"]) == spec["workloads"], f"Wrong workload count for {key}"
    )
    for pack in row["workloads"]:
        _require(
            pack.keys() == columns
            and all(_scores(x, spec["refits"]) for x in pack.values()),
            f"Invalid paired measurements for {key}",
        )
        if suite != "interactions" and pick == ref:
            _require(
                pack["selected"] == pack.get("reference", pack.get("starter")),
                f"Changed reference measurements for {key}",
            )
    success, gain = row["success"], row["confirmed"]
    _require(
        type(gain) is bool
        and type(row["supported"]) is bool
        and (gain or not row["supported"])
        and (type(success) is bool or (suite == "interactions" and success is None))
        and (suite == "discovery" or row["points"] is None)
        and (suite in EXTRA or success == gain)
        and (suite != "diagnosis" or not success or gain),
        f"Inconsistent outcomes for {key}",
    )


def check(card, *, verify=False):
    """Check structure, completeness and pairing. Optionally recompute scores on CPU."""
    _require(
        card.keys() == {"format", "plan", "packs", "results", "sha256"}
        and card["format"] == FORMAT,
        "Unknown result format",
    )
    _require(
        card["sha256"]
        == catalog.digest({k: v for k, v in card.items() if k != "sha256"}),
        "Result checksum mismatch",
    )
    index = catalog.read(verify=verify)
    plan, packs, rows = card["plan"], card["packs"], card["results"]
    _require(
        plan.keys()
        == {"revision", "environment", "catalog", "agents", "candidate_sha256", "tasks"}
        and plan["catalog"] == catalog.digest(index),
        "Different catalog or evaluation plan",
    )
    _require(
        re.fullmatch(r"(?:[a-f0-9]{40}(?:-dirty)?|unversioned)", plan["revision"])
        and plan["environment"].keys()
        == {"python", "torch", "numpy", "scipy", "scikit-learn"}
        and all(
            re.fullmatch(r"[\w.+-]{1,80}", v) for v in plan["environment"].values()
        ),
        "Invalid revision or environment",
    )
    _require(isinstance(plan["tasks"], list), "Expected a task list")
    keys = catalog.select(index, tasks=plan["tasks"])
    agents = plan["agents"]
    _require(
        (agents == ["Ada", "Bo", "Hybrid"] and plan["candidate_sha256"] is None)
        or (agents == ["Ada", "Candidate"] and _hash(plan["candidate_sha256"])),
        "Unknown policy or missing candidate digest",
    )
    _require(set(keys) == rows.keys(), "Incomplete or unexpected task coverage")
    expected = set()
    for key in keys:
        spec = index["tasks"][key]
        if spec["private"]:
            expected.add("private")
        if spec["workloads"] == 2:
            expected.add("replica")
        pair = rows[key]
        _require(
            set(agents) == pair.keys(), f"Incomplete researcher coverage for {key}"
        )
        first = pair[agents[0]]
        for row in pair.values():
            _row(key, spec, row)
            _require(
                row["reference"] == first["reference"]
                and row["validation"][: spec["prefix"]]
                == first["validation"][: spec["prefix"]]
                and (row["success"] is None) == (first["success"] is None),
                f"Different starting histories or forecast coverage for {key}",
            )
            for batch, control in zip(
                row["workloads"], first["workloads"], strict=True
            ):
                _require(
                    all(batch[k] == control[k] for k in batch if k != "selected"),
                    f"Unpaired workload or factorial arms for {key}",
                )
            if verify:
                from .rounds import verify_measurement

                verify_measurement(key, row)
    _require(
        packs.keys() == expected
        and all(_hash(v) for v in packs.values())
        and len(set(packs.values())) == len(expected),
        "Invalid private pack commitments",
    )


def _unique(items):
    result = dict(items)
    _require(len(result) == len(items), "Duplicate JSON key")
    return result


def read(path=EXAMPLE, *, verify=False):
    try:
        card = json.loads(
            Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique
        )
        check(card, verify=verify)
    except (KeyError, IndexError, AttributeError, TypeError, OverflowError) as error:
        raise ValueError(f"Malformed paired result: {error}") from error
    return card


def _pair(rows, name, other):
    changes = [
        int(pair[name]["success"]) - int(pair[other]["success"]) for pair in rows
    ]
    wins, losses = changes.count(1), changes.count(-1)
    n = wins + losses
    # Two-sided exact paired sign test. Refit seeds are never independent votes.
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1))
    return {
        "wins": wins,
        "ties": changes.count(0),
        "losses": losses,
        "delta_pp": 100 * (wins - losses) / len(changes) if changes else None,
        "sign_p": min(1.0, 2 * tail / 2**n) if n else None,
    }


def _group(group, agents):
    resolved = [pair for pair in group if pair[agents[0]]["success"] is not None]
    counts = {}
    for name in agents:
        items = [pair[name] for pair in group]
        points = [row["points"] for row in items if row["points"] is not None]
        counts[name] = {
            "success": sum(bool(row["success"]) for row in items),
            "confirmed": sum(row["confirmed"] for row in items),
            "supported": sum(row["supported"] for row in items),
            "invalid": sum(row["invalid"] for row in items),
            "discovery_points": mean(points) if points else None,
        }
    return {
        "assigned": len(group),
        "resolved": len(resolved),
        "agents": counts,
        "comparisons": {
            f"{b} vs {a}": _pair(resolved, b, a) for a, b in combinations(agents, 2)
        },
    }


def summary(card):
    plan, rows = card["plan"], card["results"]

    def by(index):
        groups = {}
        for key in plan["tasks"]:
            groups.setdefault(key.split(".")[index], []).append(rows[key])
        return {k: _group(group, plan["agents"]) for k, group in groups.items()}

    return {
        "suite": by(0),
        "family": by(1),
        "overall": _group(list(rows.values()), plan["agents"]),
    }


def quantity(n, unit):
    return f"{n} {unit}" if n == 1 else f"{n} {unit}s"


def render(card):
    report = summary(card)
    agents = card["plan"]["agents"]
    n = len(card["results"])
    scope = "full" if n == len(catalog.read()["tasks"]) else "subset"
    lines = [
        f"Instinct · {quantity(n, 'task')} ({scope}) · {card['plan']['revision']}",
        "Success counts by suite and family. Scored excludes unresolved forecasts.",
        f"{'Suite':<16}{'Scored':>9}" + "".join(f"{a:>12}" for a in agents),
    ]

    def line(name, group):
        coverage = f"{group['resolved']}/{group['assigned']}"
        return f"{name:<16}{coverage:>9}" + "".join(
            f"{group['agents'][a]['success']:>12}" for a in agents
        )

    lines.extend(line(name, g) for name, g in report["suite"].items())
    all_tasks = report["overall"]
    lines.append(line("Overall", all_tasks))
    lines.append(f"{'Family':<16}{'Scored':>9}" + "".join(f"{a:>12}" for a in agents))
    lines.extend(line(name, g) for name, g in sorted(report["family"].items()))
    for name, counts in all_tasks["agents"].items():
        extra = counts["discovery_points"]
        lines.append(
            f"{name}  {quantity(counts['confirmed'], 'confirmed gain')}, {counts['supported']} supported, "
            f"{quantity(counts['invalid'], 'invalid edit')}"
            + (f", {extra:.2f} mean Discovery points" if extra is not None else "")
        )
    for name, pair in all_tasks["comparisons"].items():
        lines.append(
            f"{name}  {pair['wins']}/{pair['ties']}/{pair['losses']} wins/ties/losses"
        )
    return "\n".join(lines)
