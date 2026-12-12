"""Check the memory against the frozen validation archive, without running training."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from modelgrove import ExperimentMemory

ROOT = Path(__file__).resolve().parents[2]


def replay(memory):
    first = [t for t in memory.records(study="native") if t.step == 1]
    traces = {t.run: memory.trace(t.run) for t in first}
    if len(traces) != 180 or any(len(trace["points"]) != 20 for trace in traces.values()):
        raise ValueError("Expected 180 complete search histories")
    # As in native/analyze.py, 90% of the best observed improvement across matched arms.
    # This retrospective threshold must never be fed back to the agent during search.
    best = defaultdict(list)
    for t in first:
        best[t.dataset, t.model, t.seed].append(traces[t.run]["best"])
    by_arm = defaultdict(list)
    for t in first:
        scores = best[t.dataset, t.model, t.seed]
        if len(scores) != 4:
            raise ValueError("Incomplete matched cell")
        target = t.score + .90 * (max(scores) - t.score)
        trace = memory.trace(t.run, target)
        reached = trace["first_reached"]
        for point in trace["points"]:
            by_arm[t.conditions["arm"], point["step"]].append(
                (point["best"], int(bool(reached and reached["step"] <= point["step"]))))
    errors = defaultdict(list)
    with (ROOT / "benchmark/native/results/curves.csv").open(encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            values = by_arm.pop((row["arm"], int(row["trial"])))
            if len(values) != 45:
                raise ValueError("Expected 45 searches per arm")
            for i, key in enumerate(("mean_best", "reach90")):
                errors[key].append(abs(mean(v[i] for v in values)-float(row[key])))
    if by_arm or len(errors["mean_best"]) != 80 or any(max(e) > 1e-10 for e in errors.values()):
        raise ValueError("Archived convergence summaries did not match")
    return dict(histories=len(traces), checkpoints=80, means_checked=160,
                max_abs_error={k: round(max(e), 13) for k, e in errors.items()})


def audit():
    with ExperimentMemory() as db:
        db.seed()
        summary = db.stats()
        citations = db.verify(ROOT)
        replayed = replay(db)
        example = db.compare(study="pilot", model="dnn", config={"edit": "pop"})
        scoped = db.stats(exclude_dataset="ml100k")
        return dict(archive=summary, source_check=citations, replay=replayed,
                    after_excluding_ml100k=scoped["studies"], popularity_example=example)


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, sort_keys=True))
