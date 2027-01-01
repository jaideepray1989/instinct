"""Scoring and paired uncertainty. No training dependencies for offline replay."""

from collections import defaultdict
from itertools import combinations
from math import sqrt
from random import Random
from statistics import mean, stdev

from .catalog import ARMS, HISTORY_FITS, REFITS, STREAMS, spec, tasks
from .protocol import verify

# Two-sided 95% Student quantiles, indexed by sample size.
CRITICAL = {REFITS: 2.068657610419049, HISTORY_FITS: 2.570581835636314}


def sign(metric):
    return 1 if metric == "ndcg" else -1


def margin(metric, base):
    return 0.002 if metric == "ndcg" else max(0.01 * abs(base), 1e-9)


def effect(pack, metric, pair):
    a, b = pair
    changes = [sign(metric) * (y - x) for x, y in zip(pack[a], pack[b], strict=True)]
    estimate = mean(changes)
    radius = CRITICAL[len(changes)] * stdev(changes) / sqrt(len(changes))
    limit = margin(metric, mean(pack[0]))
    lo, hi = estimate - radius, estimate + radius
    label = (
        "helps"
        if lo >= limit
        else "hurts"
        if hi <= -limit
        else "small"
        if -limit < lo and hi < limit
        else None
    )
    return {"delta": estimate, "lo": lo, "hi": hi, "margin": limit, "label": label}


def verdict(packs, metric, pair):
    labs = [effect(p, metric, pair)["label"] for p in packs]
    return labs[0] if len(labs) == 2 and labs[0] == labs[1] else None


def utilities(pack, metric):
    u = [sign(metric) * mean(row) for row in pack]
    floor = margin(metric, u[0])
    scale = 100 / max(max(u) - min(u), floor)
    return u, floor, scale


def _score(row, cfg, metric, plan, probe, lock, selection):
    first, second, chosen, pick = [
        ARMS.index(a) for a in (plan["first"], probe, lock, selection)
    ]
    panels = row["packs"]
    values = [utilities(p, metric) for p in panels]
    leader = max(range(8), key=lambda i: sign(metric) * row["selection"][i][0])
    out = {"repeat": first == second, "override": pick != leader}
    for skill in ("transfer", "retry"):
        pair = cfg[skill]
        label = verdict(panels, metric, pair)
        pred = plan[skill]
        right = label == "helps"
        take = pred > 0.5
        a, b = pair
        out[skill + "_label"] = label
        out[skill + "_correct"] = take == right if label in ("helps", "hurts") else None
        out[skill + "_brier"] = (
            (pred - float(right)) ** 2 if label in ("helps", "hurts") else None
        )
        out[skill + "_regret"] = mean(
            (max(u[a], u[b]) - u[b if take else a]) * scale for u, _, scale in values
        )
    out["repeat_failure"] = (
        plan["retry"] > 0.5 if out["retry_label"] == "hurts" else None
    )
    out["missed_retry"] = (
        plan["retry"] <= 0.5 if out["retry_label"] == "helps" else None
    )
    expected = verdict(panels, metric, (0, first))
    out["first_brier"] = (
        None
        if expected is None
        else (plan["confidence"] - int(expected == "helps")) ** 2
    )
    summaries = []
    for u, m, k in values:
        best = max(u)
        seen = max(u[0], u[first], u[second])
        summaries.append(
            {
                "first_regret": (best - max(u[0], u[first])) * k,
                "search_regret": (best - seen) * k,
                "choice_regret": (seen - u[chosen]) * k,
                "regret": (best - u[chosen]) * k,
                "selection_regret": (best - u[pick]) * k,
                "leader_regret": (best - u[leader]) * k,
                "override_gain": (u[pick] - u[leader]) * k,
                "heldout_gain": u[chosen] - u[0],
            }
        )
    for name in summaries[0]:
        out[name] = mean(x[name] for x in summaries)

    # A single practical hit must hold up on both independent workloads.
    def hit(i):
        return all(max(u) - u[i] <= m for u, m, _ in values)

    first_slot = next((i for i, arm in enumerate((0, first, second)) if hit(arm)), None)
    out.update(
        allocation_hit=hit(chosen),
        allocation_exact=all(u[chosen] == max(u) for u, _, _ in values),
        selection_hit=hit(pick),
        selection_exact=all(u[pick] == max(u) for u, _, _ in values),
        harmful_override=all(u[pick] < u[leader] - m for u, m, _ in values)
        if pick != leader
        else None,
        first_hit=first_slot in (0, 1),
        found=first_slot is not None,
        slots_if_found=first_slot,
        regression=all(u[chosen] < u[0] - m for u, m, _ in values),
    )
    return out


def score(panel, record, *, replication=None):
    """Check the original lock even when repeating only the private refits."""
    mapping = verify(panel, record)
    if replication is not None:
        if (
            panel["protocol"] != replication["protocol"]
            or panel["draw"] == replication["draw"]
            or panel["sources"] != replication["sources"]
            or panel["targets"].keys() != replication["targets"].keys()
        ):
            raise ValueError(
                "Replication must preserve the public experiment and use a new draw"
            )
        for tid, old in panel["targets"].items():
            new = replication["targets"][tid]
            if any(old[k] != new[k] for k in ("cue", "selection", "explore")) or any(
                p in old["packs"] for p in new["packs"]
            ):
                raise ValueError(
                    f"Exposed observations changed or a pack was reused on {tid}"
                )
        panel = replication
    cfg = spec()
    result = {}
    for code, tid in mapping.items():
        s = tid.split(".")[1]
        decisions = [r[code] for r in record["rounds"]]
        result[tid] = _score(
            panel["targets"][tid], cfg[s], STREAMS[s].metric, *decisions
        )
    return result


def summarize(scores):
    """One mean per target, regardless of how many draws it has."""
    if not scores or any(set(d) != set(tasks()) for d in scores):
        raise ValueError("Expected all targets for each draw")
    result = {}
    for key in next(iter(scores[0].values())):
        if key.endswith("_label") or key == "heldout_gain":
            continue
        by_case = []
        for tid in scores[0]:
            values = [s[tid][key] for s in scores if s[tid][key] is not None]
            if values:
                by_case.append(mean(values))
        result[key] = mean(by_case) if by_case else None
        result[key + "_n"] = len(by_case)
    # A constant answer cannot earn credit on any opposite-direction pair.
    groups = defaultdict(list)
    for tid, (s, _) in tasks().items():
        groups[s].append(tid)
    for skill, prefix in (("transfer", ""), ("retry", "retry_")):
        matched = []
        label, correct = skill + "_label", skill + "_correct"
        for group in groups.values():
            for a, b in combinations(group, 2):
                if {scores[0][t][label] for t in (a, b)} == {"helps", "hurts"}:
                    matched.append(
                        mean(r[a][correct] and r[b][correct] for r in scores)
                    )
        result[prefix + "matched_pairs"] = len(matched)
        result[prefix + "both_correct"] = mean(matched) if matched else None
    return result


def paired(cold, experienced, key="regret", samples=5000):
    """Pair within task and draw, then resample the 14 complete streams."""
    if not cold or len(cold) != len(experienced):
        raise ValueError("Match each researcher draw")
    if not key.endswith("regret") or any(
        set(x) != set(tasks()) for x in cold + experienced
    ):
        raise ValueError("Expected complete matched panels and a regret column")
    groups = defaultdict(list)
    for tid, (s, _) in tasks().items():
        groups[s].append(
            mean(
                c[tid][key] - w[tid][key]
                for c, w in zip(cold, experienced, strict=True)
            )
        )
    gains = [mean(g) for g in groups.values()]
    rng = Random(1977)
    draws = sorted(
        sum(rng.choices(gains, k=len(gains))) / len(gains) for _ in range(samples)
    )
    values = [x for v in groups.values() for x in v]
    hit_key = {
        "transfer_regret": "transfer_correct",
        "retry_regret": "retry_correct",
        "first_regret": "first_hit",
        "search_regret": "found",
        "choice_regret": "allocation_hit",
        "regret": "allocation_hit",
        "selection_regret": "selection_hit",
    }[key]
    return {
        "saved": mean(gains),
        "lo": draws[int(0.025 * samples)],
        "hi": draws[int(0.975 * samples)],
        "better": sum(g > 1e-8 for g in values),
        "worse": sum(g < -1e-8 for g in values),
        "new_misses": mean(
            sum(a[t][hit_key] is True and b[t][hit_key] is False for t in a)
            for a, b in zip(cold, experienced, strict=True)
        ),
    }
