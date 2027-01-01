"""Panel integrity and outcome-based calibration checks, run by the evaluator only."""

from collections import Counter
from math import isfinite

from .catalog import ARMS, HISTORY_FITS, REFITS, STREAMS, digest, spec, tasks
from .scoring import effect, utilities, verdict


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _matrix(rows, n, m, name, bounded=False):
    require(
        isinstance(rows, list)
        and len(rows) == n
        and all(
            isinstance(row, list)
            and len(row) == m
            and all(
                type(x) in (float, int)
                and isfinite(x)
                and x >= 0
                and (not bounded or x <= 1)
                for x in row
            )
            for row in rows
        ),
        f"Invalid shape or number in {name}",
    )


def validate(panel, *, release=False):
    """Never drop a hard or unresolved case. Release checks are for the reference only."""
    cfg = spec()
    catalog = tasks()
    require(
        set(panel) == {"protocol", "draw", "sources", "targets"}
        and panel["protocol"] == digest(cfg)
        and isinstance(panel["draw"], str)
        and len(panel["draw"]) == 64,
        "Wrong panel protocol",
    )
    require(
        len(catalog) == 56 and set(panel["targets"]) == set(catalog), "Wrong targets"
    )
    require(
        len(cfg) == 14 and set(panel["sources"]) == set(cfg) == set(STREAMS),
        "Wrong streams",
    )
    families = Counter(x.family for x in STREAMS.values())
    require(
        len(families) == 7 and set(families.values()) == {2},
        "Expected two streams per family",
    )
    summary = Counter()
    fingerprints = set()
    for s, desc in STREAMS.items():
        c = cfg[s]
        require(
            len(c["sources"]) == 8
            and len(c["targets"]) == 4
            and len(set(c["sources"] + c["targets"])) == 12,
            f"{s} cohort overlap",
        )
        bits = set()
        for field in ("transfer", "retry"):
            a, b = c[field]
            require(0 <= a < b < 8 and a ^ b in (4, 2, 1), f"{s} invalid comparison")
            bits.add(a ^ b)
        require(len(bits) == 2, f"{s} duplicate decision")
        prior = panel["sources"][s]
        require(isinstance(prior, list) and len(prior) == 8, "Wrong history length")
        for item in prior:
            require(set(item) == {"cue", "observations"}, "Non-public field in source")
            _matrix(item["cue"], 3, 2, s, True)
            _matrix(item["observations"], 8, HISTORY_FITS, s, desc.metric == "ndcg")
            fingerprints.add(digest(item["cue"]))
            summary["sources"] += 1
        loss = effect(prior[0]["observations"], desc.metric, c["retry"])
        require(loss["label"] == "hurts", f"{s} lacks a supported prior failure")
        signs = {"transfer": set(), "retry": set()}
        winners = [set(), set()]
        for tid, (stream, _) in catalog.items():
            if s != stream:
                continue
            row = panel["targets"][tid]
            require(
                set(row) == {"cue", "explore", "selection", "packs"},
                f"{tid} invalid fields",
            )
            _matrix(row["cue"], 3, 2, tid, True)
            fingerprints.add(digest(row["cue"]))
            _matrix(row["explore"], 8, 2, tid, desc.metric == "ndcg")
            _matrix(row["selection"], 8, 1, tid, desc.metric == "ndcg")
            packs = row["packs"]
            require(
                isinstance(packs, list) and len(packs) == 2 and packs[0] != packs[1],
                f"{tid} replicated pack missing",
            )
            leading = []
            counts = []
            for index, p in enumerate(packs):
                _matrix(p, len(ARMS), REFITS, tid, desc.metric == "ndcg")
                require(len({tuple(x) for x in p}) == 8, f"{tid} identical arms")
                u, m, _ = utilities(p, desc.metric)
                best = max(range(8), key=u.__getitem__)
                leading.append(best)
                winners[index].add(best)
                counts.append(sum(max(u) - v <= m for v in u))
                if release:
                    require(max(u) - min(u) > 6 * m, f"{tid} too little separation")
                    require(counts[-1] <= 2, f"{tid} too many equivalent arms")
            for field, labels in signs.items():
                label = verdict(packs, desc.metric, c[field])
                summary[field + "_" + str(label or "unresolved")] += 1
                labels.add(label)
                if release:
                    require(label in ("helps", "hurts"), f"{tid} unsupported direction")
            summary["same_best"] += leading[0] == leading[1]
            summary["unique_on_both"] += max(counts) == 1
            summary["targets"] += 1
        if release:
            require(
                all(labels == {"helps", "hurts"} for labels in signs.values()),
                f"{s} one-sided challenge",
            )
            require(min(map(len, winners)) >= 3, f"{s} dominant fixed design")
    require(len(fingerprints) == 168, "Repeated training summary across populations")
    return dict(summary)
