"""Check the 106 recorded OSS comparisons offline, without model or dataset access."""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

OSS = Path(__file__).resolve().parents[1] / "benchmark/proposals/oss"


def check_case(case, answer, measurement, fixtures):
    """Recompute the winning intervention, signed effects and paired support."""
    cid = case["id"]
    values = measurement["values"]
    direction = measurement["direction"]
    arms = answer["interventions"]
    labels = {a["id"] for a in arms}
    n = len(values["base"])
    if (
        answer["id"] != cid
        or measurement["id"] != cid
        or measurement["metric"] != answer["metric"]
        or direction not in ("higher", "lower")
        or direction != answer["metric_direction"]
        or len(labels) != len(arms)
        or set(values) != labels | {"base"}
        or n < 3
        or any(len(v) != n or not all(map(math.isfinite, v)) for v in values.values())
    ):
        raise ValueError(f"{cid}: inconsistent measurement panel")
    best = max if direction == "higher" else min
    means = {name: round(fmean(v), 9) for name, v in values.items()}
    winners = [name for name, m in means.items() if m == best(means.values())]
    if len(winners) != 1 or winners != answer["winners"] or winners[0] not in labels:
        raise ValueError(f"{cid}: inconsistent winner")
    paired = zip(*values.values(), strict=True)
    support = sum(x == best(row) for x, row in zip(values[winners[0]], paired))
    if support != measurement["support"] or support * 2 <= n:
        raise ValueError(f"{cid}: insufficient or inconsistent paired support")
    for arm in arms:
        result = means[arm["id"]]
        delta = result - means["base"]
        if (
            means["base"] != answer["baseline_value"]
            or result != arm["measured_value"]
            or round(delta if direction == "higher" else -delta, 9) != arm["effect"]
        ):
            raise ValueError(f"{cid}: inconsistent intervention effect")
    if (
        len(fixtures) != 3
        or {g["item"] for g in fixtures} != {1, 2, 3}
        or {g["label"] for g in fixtures} - labels != {"NONE"}
        or sum(g["label"] == "NONE" for g in fixtures) != 1
        or sum(g["is_winner"] for g in fixtures) != 1
        or any(g["is_winner"] != (g["label"] in winners) for g in fixtures)
    ):
        raise ValueError(f"{cid}: inconsistent calibration labels")


def validate(data=OSS / "data"):
    release = json.loads((data / "release.json").read_bytes())

    def read(stem):
        body = (data / f"{stem}.jsonl").read_bytes()
        if hashlib.sha256(body).hexdigest() != release["sha256"][stem]:
            raise ValueError(f"Changed {stem}.jsonl")
        return [json.loads(line) for line in body.splitlines()]

    cases, answers, measurements, gold = map(
        read, ("cases", "answers", "measurements", "judge_gold")
    )
    fixtures = defaultdict(list)
    for g in gold:
        fixtures[g["case_id"]].append(g)
    if {c["id"] for c in cases} != set(fixtures) or len(cases) != len(fixtures):
        raise ValueError("Duplicate case or missing calibration examples")
    for case, answer, measurement in zip(cases, answers, measurements, strict=True):
        check_case(case, answer, measurement, fixtures[case["id"]])
    counts = {
        "cases": len(cases),
        "tracks": Counter(c["track"] for c in cases),
        "modules": Counter(m["module"] for m in measurements),
        "interventions": sum(len(a["interventions"]) for a in answers),
        "measurements": sum(len(v) for m in measurements for v in m["values"].values()),
        "calibration_items": len(gold),
    }
    if counts != release["counts"] or counts["cases"] != 106:
        raise ValueError("Incorrect release counts")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--catalog", action="store_true", help="Show the saved catalog with winners"
    )
    args = parser.parse_args()
    counts = validate()
    if args.catalog:
        print((OSS / "catalog.md").read_text(encoding="utf-8"), end="")
    else:
        print(
            "Verified {cases} OSS cases, {interventions} interventions, "
            "{measurements} measurements and {calibration_items} calibration items.".format(
                **counts
            )
        )


if __name__ == "__main__":
    main()
