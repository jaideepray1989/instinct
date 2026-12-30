"""Recompute selections, payoffs and conditional intervals from released records."""

import math
from statistics import fmean

from .experiment import check, digest, read
from .metrics import utility
from .suite import DRAWS, POLICIES, PREFERENCES, SOURCES, TASKS


def verify(directory):
    locks = read(directory / "locks.jsonl")
    scores = read(directory / "scores.jsonl")
    (audit,) = read(directory / "audit.jsonl")
    if digest(locks) != audit["locks"] or digest(scores) != audit["scores"]:
        raise ValueError("Changed validation or evaluation file")
    check(locks)
    support = {}
    for lock, row in zip(locks, scores, strict=True):
        if (
            row["task"] != lock["task"]
            or row["draw"] != lock["draw"]
            or row["locked"] != digest(lock)
            or set(row["test"]) != set(POLICIES)
        ):
            raise ValueError("Unknown test record or broken lock")
        n = row["slates"]
        if (
            len(row["active"]) != 2
            or not 0 < row["clusters"] <= n
            or not all(0 < v <= n for v in row["active"])
        ):
            raise ValueError("Invalid evaluation coverage")
        sample = (n, row["active"], row["clusters"])
        if support.setdefault(row["task"], sample) != sample:
            raise ValueError("Expected identical slates in each draw")
        repeated = {}
        for arm, points in row["test"].items():
            for choice, pair in zip(lock["locks"][arm], points, strict=True):
                utility(pair, choice["weight"])
                identity = choice["model"], choice["mix"]
                if repeated.setdefault(identity, pair) != pair:
                    raise ValueError("Identical refits disagree")
    return locks, scores, audit


def score(row, arm):
    return fmean(
        utility(pair, w)
        for pair, w in zip(row["test"][arm], PREFERENCES, strict=True)
        if 0 < w < 1
    )


def mean_scores(rows):
    return {arm: fmean(score(row, arm) for row in rows) for arm in POLICIES}


def standard_error(audit, arm):
    moments = audit["variance"][arm]
    if set(moments) != set(SOURCES):
        raise ValueError("Expected independent cluster namespaces for each source")
    variance = 0.0
    for record in moments.values():
        n, ss = record["count"], record["sum_squares"]
        if type(n) is not int or n < 2 or not math.isfinite(ss) or ss < 0:
            raise ValueError("Invalid cluster moments")
        variance += n / (n - 1) * ss
    return math.sqrt(variance)


def results(scores, audit):
    total = mean_scores(scores)
    tasks = {
        task.name: mean_scores([s for s in scores if s["task"] == task.name])
        for task in TASKS
    }
    intervals = {}
    for arm in ("shared", "ranked", "guided"):
        d = total[arm] - total["plain"]
        margin = 1.96 * standard_error(audit, arm)
        intervals[arm] = d - margin, d + margin
    return tasks, total, intervals


def attribution(locks, scores, arm):
    """Partition decisions without assigning causal credit to any one mechanism."""
    changed = {"introduced": [], "retained": [], "unchanged": []}
    for lock, row in zip(locks, scores, strict=True):
        for j, w in enumerate(PREFERENCES):
            if w in (0, 1):
                continue
            chosen = lock["locks"][arm][j]
            if chosen == lock["locks"]["plain"][j]:
                label = "unchanged"
            elif chosen["model"] in ["shared", *lock["menus"]["plain"]]:
                label = "retained"
            else:
                label = "introduced"
            diff = utility(row["test"][arm][j], w) - utility(row["test"]["plain"][j], w)
            changed[label].append(diff)
    return changed


def operating_points(scores, task):
    rows = [r for r in scores if r["task"] == task.name]
    if len(rows) != len(DRAWS):
        raise ValueError("Incomplete task")
    return {
        arm: [
            tuple(fmean(row["test"][arm][j][side] for row in rows) for side in (0, 1))
            for j in range(len(PREFERENCES))
        ]
        for arm in POLICIES
    }


def replay(directory, task_name=None):
    locks, scores, audit = verify(directory)
    if task_name is not None:
        task = {t.name: t for t in TASKS}[task_name]
        values = operating_points(scores, task)
        lines = [
            f"{task.name} · held-out NDCG points",
            f"Left weight   Strategy   {task.left:>14} {task.right:>14}    Utility",
        ]
        for i, w in enumerate(PREFERENCES):
            for arm, series in values.items():
                x, y = series[i]
                lines.append(
                    f"{w:>11.0%}   {arm:<9}  {x:14.3f} {y:14.3f} {utility((x, y), w):10.3f}"
                )
        return "\n".join(lines)
    tasks, total, intervals = results(scores, audit)
    lines = [
        "Held-out NDCG points averaged across 20/50/80% priorities",
        f"{'Objective pair':<33}  Shared    Plain   Ranked   Guided   ΔRanked  ΔGuided",
    ]
    for name, arm in [*tasks.items(), ("Mean", total)]:
        lines.append(
            f"{name:<33}"
            + "".join(f"{v:9.3f}" for v in arm.values())
            + "".join(f"{arm[k] - arm['plain']:+9.3f}" for k in ("ranked", "guided"))
        )
    lines.append("Differences from Plain with conditional 95% intervals")
    for arm, (low, high) in intervals.items():
        diff = total[arm] - total["plain"]
        wins = sum(t[arm] > t["plain"] for t in tasks.values())
        losses = sum(t[arm] < t["plain"] for t in tasks.values())
        ties = len(tasks) - wins - losses
        lines.append(
            f"{arm:<8} {diff:+.3f} [{low:+.3f}, {high:+.3f}] "
            f"{wins} wins, {ties} ties, {losses} losses"
        )
    for arm in ("ranked", "guided"):
        groups = attribution(locks, scores, arm)
        n = sum(map(len, groups.values()))
        lines.append(
            f"{arm:<8} "
            + "  ".join(f"{k} {len(d)} ({sum(d) / n:+.4f})" for k, d in groups.items())
        )
    for draw in DRAWS:
        by = mean_scores([r for r in scores if r["draw"] == draw])
        lines.append(
            f"Draw {draw}" + "".join(f"  {arm} {v:.3f}" for arm, v in by.items())
        )
    lines.append(
        f"Verified {len(locks)} validation records and {len(scores)} paired evaluations."
    )
    return "\n".join(lines)
