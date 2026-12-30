"""Audit the paired DNN / GR replication from raw NDCG measurements, offline."""

import csv
import json
import math
import random
from itertools import product
from pathlib import Path
from statistics import fmean, mean

HERE = Path(__file__).resolve().parent
FAMILIES = {
    "dnn": "catalog-center compatibility distinctiveness scarcity specialist substitutes veto",
    "gr": "comeback coupled-signals follow-through intent-blend organic-click price-fit return-window",
}
TASKS = tuple(
    f"discovery.{family}.{slug}"
    for family, names in FAMILIES.items()
    for slug in names.split()
)
DRAWS = (1, 2, 3)
ARMS = "NX"


def require(condition, why):
    if not condition:
        raise ValueError(why)


def signed_ranks(deltas):
    """Enumerate the exact null including midranks. Store twice each rank as an int."""
    require(all(math.isfinite(v) for v in deltas), "Invalid difference")
    ordered = sorted((x for x in deltas if x), key=abs)
    weights = []
    for v in ordered:
        ties = [i for i, x in enumerate(ordered, 1) if abs(x) == abs(v)]
        weights.append(ties[0] + ties[-1])
    observed = sum(w if x > 0 else -w for x, w in zip(ordered, weights, strict=True))
    sums = [0]
    for w in weights:
        sums = [u + s * w for u in sums for s in (-1, 1)]
    return {
        "nonzero": len(ordered),
        "positive": (sum(weights) + observed) / 4,
        "negative": (sum(weights) - observed) / 4,
        "p": sum(abs(t) >= abs(observed) for t in sums) / len(sums),
    }


def interval(values):
    rng = random.Random(310731)
    n = len(values)
    means = sorted(fmean(rng.choices(values, k=n)) for _ in range(100_000))
    return [means[2499], means[97499]]


def check_scores(scores, n):
    require(
        len(scores) == n and all(0 <= s <= 1 for s in scores), "Bad NDCG measurements"
    )


def compare(before, after):
    differences = [y - x for x, y in zip(before, after, strict=True)]
    severe = min(differences) <= -0.10 + 1e-12
    # Official headroom is measured from the lower-scoring of the two models.
    fraction = mean(differences) / max(1 - mean(before), 1 - mean(after), 1e-9)
    passed = mean(differences) >= 0.005 - 1e-12 and sum(d > 0 for d in differences) >= 2
    return fraction, severe, passed


def verify_measurements(rows):
    """Check pairing, validation selection, repeated fits, test identities and scores."""
    records = {(r["task"], r["draw"], r["arm"]): r for r in rows}
    require(
        len(records) == len(rows) and set(records) == set(product(TASKS, DRAWS, ARMS)),
        "Expected 84 complete trajectories",
    )
    panels = {}
    public = {}
    private = {}
    for (t, d, a), r in records.items():
        history = r["trials"]
        require(
            len(history) == 7 and len({m["program"] for m in history}) == 7,
            "Expected incumbent and six unique edits",
        )
        require(
            history[:6] == records[t, d, "N"]["trials"][:6], "First five edits differ"
        )
        for m in history:
            check_scores(m["scores"], 2)
            require(
                public.setdefault((t, m["program"]), m) == m, "Inconsistent validation"
            )
        ix = max(
            range(7),
            key=lambda i: (
                mean(history[i]["scores"]) - r["starter"],
                -history[i]["size"],
                history[i]["program"],
            ),
        )
        require(ix == r["selected"], "Wrong validation winner")
        require(len(r["packs"]) == 2, "Expected two packs per submission")
        values = []
        for j, p in enumerate(r["packs"]):
            pid = p["pack"]
            require(
                len(pid) == 64 and panels.setdefault((d, j), pid) == pid,
                "Unpaired test pack",
            )
            for kind, i in (("incumbent", 0), ("final", ix)):
                check_scores(p[kind], 3)
                key = (t, pid, history[i]["program"])
                require(
                    private.setdefault(key, p[kind]) == p[kind],
                    "Inconsistent test refits",
                )
            values.append(compare(p["incumbent"], p["final"]))
        severe = any(v[1] for v in values)
        points = -100.0 if severe else 100 * min(v[0] for v in values)
        val = mean(
            [
                b - a
                for a, b in zip(
                    history[0]["scores"], history[ix]["scores"], strict=True
                )
            ]
        )
        confirmed = val >= 0.005 - 1e-12 and not severe and all(v[2] for v in values)
        require(
            points == r["points"] and confirmed == r["confirmed"],
            "Score or confirmation mismatch",
        )
        require(not r["replaced"] or r["eligible"], "Invalid replacement")
    require(len(set(panels.values())) == 6, "Reused test packs")
    return records


def paired(records):
    pairs = []
    for t, d in product(TASKS, DRAWS):
        n, x = (records[t, d, a] for a in ARMS)

        def program(r):
            return r["trials"][r["selected"]]["program"]

        row = {
            "task": t,
            "family": t.split(".")[1],
            "draw": d,
            "N": n["points"],
            "X": x["points"],
            "delta": x["points"] - n["points"],
            "same_sixth": n["trials"][6]["program"] == x["trials"][6]["program"],
            "same_final": program(n) == program(x),
        }
        for a, r in zip(ARMS, (n, x), strict=True):
            for field in ("eligible", "replaced", "selected", "confirmed"):
                row[a + "_" + field] = r[field]
        pairs.append(row)
    return pairs


def task_table(pairs):
    out = []
    for t in TASKS:
        group = [r for r in pairs if r["task"] == t]
        means = {a: mean(r[a] for r in group) for a in ("N", "X", "delta")}
        out.append(
            dict(
                task=t,
                family=t.split(".")[1],
                **means,
                **{f"delta_{r['draw']}": r["delta"] for r in group},
            )
        )
    for row in out:
        row["without_task"] = mean(r["delta"] for r in out if r != row)
    return out


def analyze(tasks):
    differences = [r["delta"] for r in tasks]
    test = signed_ranks(differences)
    estimate = mean(differences)
    return dict(
        N=mean(r["N"] for r in tasks),
        X=mean(r["X"] for r in tasks),
        delta=estimate,
        interval=interval(differences),
        wins=sum(d > 0 for d in differences),
        ties=differences.count(0),
        losses=sum(d < 0 for d in differences),
        **test,
        improved=estimate > 0
        and test["positive"] > test["negative"]
        and test["p"] < 0.05,
    )


def table(name):
    with (HERE / (name + ".csv")).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, strict=True))


def verify_traces(records):
    """Reconcile the exported edit and decision tables with the recorded programs."""
    expected = set(records)
    for row in table("decisions"):
        key = row["task"], int(row["draw"]), row["arm"]
        require(key in expected, "Missing or duplicate decision")
        expected.remove(key)
        for name in ("selected", "points", "confirmed", "eligible", "replaced"):
            require(row[name] == str(records[key][name]), "Changed decision")
        recall = row["recall"].split()
        retained = set(row["retained"].split())
        require(
            len(recall) == len(set(recall)) <= 4
            and set(row["mechanisms"].split()) <= retained <= set(recall),
            "Invalid evidence chain",
        )
        require(key[2] == "X" or not recall, "Control received a citation")
        require(
            bool(row["reason"].strip())
            and (row["winner"] != "backup") == records[key]["replaced"],
            "Inconsistent review",
        )
    require(not expected, "Incomplete decisions")
    edits = set(product(records, range(1, 7)))
    for row in table("edits"):
        key = row["task"], int(row["draw"]), row["arm"]
        j = int(row["edit"])
        require((key, j) in edits, "Missing or duplicate edit")
        edits.remove((key, j))
        m = records[key]["trials"][j]
        require(
            m["program"] == row["program"]
            and row["selected"] == str(records[key]["selected"] == j)
            and row["hypothesis"].strip(),
            "Changed experiment",
        )
        require(
            m["scores"] == [float(row["fit1"]), float(row["fit2"])]
            and mean(m["scores"]) == float(row["validation"]),
            "Changed validation",
        )
    require(not edits, "Incomplete edits")


def verify():
    data = json.loads((HERE / "measurements.json").read_text())
    records = verify_measurements(data)
    verify_traces(records)
    pairs = paired(records)
    tasks = task_table(pairs)
    for name, rows in (("pairs", pairs), ("tasks", tasks)):
        require(
            table(name) == [{k: str(v) for k, v in r.items()} for r in rows],
            f"{name} table mismatch",
        )
    result = analyze(tasks)
    require(
        result == json.loads((HERE / "summary.json").read_text()), "Analysis mismatch"
    )
    return result


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
