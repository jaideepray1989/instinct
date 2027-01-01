"""Rebuild all five conditions from the disclosures and the recorded responses."""

import csv
from statistics import mean

from .. import protocol, report, scoring, session
from ..catalog import DRAWS, ROOT, tasks
from ..validation import require, validate
from . import experiment

HOME = ROOT / "experience"
NAMES = ("cold", "raw", *experiment.POLICIES)
COMPARISONS = (
    ("cold", "raw"),
    ("cold", "rules"),
    ("cold", "reflection"),
    ("cold", "ranked"),
    ("raw", "rules"),
    ("raw", "reflection"),
    ("raw", "ranked"),
    ("rules", "reflection"),
    ("reflection", "ranked"),
)


def reconstruct(panel, baseline, logs):
    require(set(logs) == set(experiment.POLICIES), "Incomplete memory study")
    sessions = {"cold": baseline["cold"], "raw": baseline["experienced"]}
    for key, count in (("cold", 0), ("raw", 8)):
        require(
            all(
                lock["count"] == count and lock["setting"] == "raw"
                for lock in sessions[key]
            ),
            "Invalid prior condition",
        )
    for mode in experiment.POLICIES:
        sessions[mode] = []
        for d, record in enumerate(logs[mode]):
            require(
                record["policy"] == mode and record["draw"] == d, "Wrong draw or policy"
            )
            parent = logs["reflection"][d] if mode == "ranked" else None
            sessions[mode].append(experiment.replay(panel, record, parent))
    for states in sessions.values():
        require(
            [s["draw"] for s in states] == list(range(DRAWS)),
            "Need three complete draws in order",
        )
    return sessions


def ranking_changes(sessions, logs):
    """Classify changed probes without looking at test outcomes."""
    rows = []
    for d in range(DRAWS):
        prior = sessions["reflection"][d]["rounds"]
        actual = sessions["ranked"][d]["rounds"]
        votes = logs["ranked"][d]["answers"][0]
        require(
            actual[0] == prior[0] and actual[3] == prior[3],
            "Ranking can only change slot two",
        )
        changes = {}
        for code, t in protocol.codes(d).items():
            first = prior[0][code]["first"]
            old, new = prior[1][code], actual[1][code]
            if old == new:
                require(
                    actual[2][code] == prior[2][code],
                    "Reselected an unchanged experiment",
                )
                mode = "abstained" if not votes[code] else "kept"
            else:
                mode = "repeat" if new == first else "alternative"
            changes[t] = {
                "action": mode,
                "first": first,
                "original": old,
                "selected": new,
                "old_lock": prior[2][code],
                "new_lock": actual[2][code],
            }
        rows.append(changes)
    return rows


def _results(panel, sessions, other=None):
    runs = {}
    for name, states in sessions.items():
        rows = [scoring.score(panel, state, replication=other) for state in states]
        runs[name] = {"summary": scoring.summarize(rows), "outcomes": rows}
    paired = {}
    for ref, new in COMPARISONS:
        paired[f"{new}-{ref}"] = report.contrasts(
            runs[ref]["outcomes"], runs[new]["outcomes"]
        )
    return {"runs": runs, "paired": paired}


def replay():
    panel = session.load(session.REFERENCE)
    replica = session.load(ROOT / "results/replication.json")
    validate(panel, release=True)
    validate(replica)
    baseline = session.load(ROOT / "results/astra.json")
    logs = session.load(HOME / "decisions.json")
    sessions = reconstruct(panel, baseline, logs)
    return {
        "ranking": ranking_changes(sessions, logs),
        "calibration": _results(panel, sessions),
        "replication": _results(panel, sessions, replica),
    }


def trials(runs, policy, subset=None):
    ids = subset if subset is not None else tasks()
    return [row[t] for row in runs[policy]["outcomes"] for t in ids]


def gains(runs, ref, new, subset=None):
    old = trials(runs, ref, subset)
    current = trials(runs, new, subset)
    return mean(x["regret"] - y["regret"] for x, y in zip(old, current, strict=True))


def export(result, path):
    """Long form table. Each row is one target, policy and draw on two panels."""
    fields = (
        "transfer_correct",
        "retry_correct",
        "found",
        "allocation_hit",
        "selection_hit",
        "first_regret",
        "search_regret",
        "choice_regret",
        "regret",
        "selection_regret",
    )
    with path.open("x", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "family",
                "stream",
                "target",
                "draw",
                "policy",
                *fields,
                "allocation_saved_vs_raw",
                "replication_saved_vs_raw",
                "replication_allocation_hit",
                "replication_selection_hit",
                "ranking_action",
            ]
        )
        for t, (stream, _) in sorted(tasks().items()):
            for d in range(DRAWS):
                for name in NAMES:
                    a, b = [
                        result[key]["runs"][name]["outcomes"][d][t]
                        for key in ("calibration", "replication")
                    ]
                    delta = [
                        result[key]["runs"]["raw"]["outcomes"][d][t]["regret"]
                        - row["regret"]
                        for key, row in zip(
                            ("calibration", "replication"), (a, b), strict=True
                        )
                    ]
                    writer.writerow(
                        [
                            t.split(".")[0],
                            stream,
                            t,
                            d + 1,
                            name,
                            *(a[k] for k in fields),
                            *delta,
                            b["allocation_hit"],
                            b["selection_hit"],
                            result["ranking"][d][t]["action"]
                            if name == "ranked"
                            else "",
                        ]
                    )
