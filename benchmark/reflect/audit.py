"""Offline replay of the evidence selector. No LLM, training, or held-out scores."""
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from modelgrove import ExperimentMemory, reflect
from modelgrove.graph import CATALOG, examples, load
from modelgrove.search import Index

HERE = Path(__file__).resolve().parent


def retrieval():
    """Compare the shortlists using existing labels in the named implementation graphs."""
    counts = Counter()
    for name in CATALOG:
        index = Index(load(name))
        for example in examples(name):
            q = example["query"]
            required = set(example["required"])
            old = {key for key, _ in index.rank(q, k=3)}
            result = reflect(q, dataset="unseen", model="gr", graph=name, k=3)
            new = {c["id"].split("/", 1)[1] for c in result["candidates"]}
            counts["queries"] += 1
            counts["ask_complete"] += int(required <= old)
            counts["reflect_complete"] += int(required <= new)
            counts["lost"] += int(required <= old and not required <= new)
            counts["gained"] += int(required <= new and not required <= old)
    return dict(counts)


def replay():
    """Observe one seed and check each intervention on both other seeds."""
    with ExperimentMemory() as archive:
        archive.seed("patio")
        rows = list(archive.records())
    by_id = {t.id: t for t in rows}
    graph = load("patio")
    for run in sorted({t.run for t in rows}):
        visible = [t for t in rows if t.run == run]
        # No other seed or outcome can enter the reflection packet.
        with ExperimentMemory() as db:
            db.ingest(visible)
            for t in visible:
                if not t.baseline:
                    continue
                key, = t.playbooks
                q = graph["l2"][key.split("/", 1)[1]]["question"]
                packet = reflect(q, dataset=t.dataset, model=t.model, memory=db, graph="patio",
                                 run=run, baseline={"edit": "mixed"}, k=3)
                entries = packet["candidates"] + packet["blocked"]
                evidence, = [c for c in entries if c["id"] == key]
                if evidence["prior"] or [r["id"] for r in evidence["local"]] != [t.id]:
                    raise ValueError("Unexpected evidence")
                status = evidence["status"]
                if status not in ("hold", "confirm"):
                    raise ValueError("Expected one attributed paired observation")
                for other in rows:
                    if other.seed == t.seed or other.model != t.model or other.config != t.config:
                        continue
                    ref = by_id[other.baseline]
                    yield dict(seen=t.id, evaluated=other.id, method=key, status=status,
                               baseline=ref.score, repeat=other.score,
                               gated=ref.score if status == "hold" else other.score)


def summarize(rows):
    held = [r for r in rows if r["status"] == "hold"]
    improves = sum(r["repeat"] > r["baseline"] for r in rows)
    regresses = sum(r["repeat"] < r["baseline"] for r in rows)
    return dict(decisions=len({r["seen"] for r in rows}), paired_checks=len(rows),
                holds=len({r["seen"] for r in held}), skipped_checks=len(held),
                regressions=regresses, improvements=improves, ties=len(rows)-regresses-improves,
                avoided_regressions=sum(r["repeat"] < r["baseline"] for r in held),
                missed_improvements=sum(r["repeat"] > r["baseline"] for r in held),
                mean_validation_ndcg={k: mean(r[k] for r in rows)
                                      for k in ("baseline", "repeat", "gated")})


if __name__ == "__main__":
    rows = list(replay())
    results = dict(implementation_only=retrieval(), validation_replay=summarize(rows))
    with (HERE/"replay.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    report = json.dumps(results, indent=2, sort_keys=True) + "\n"
    (HERE/"summary.json").write_text(report)
    print(report, end="")
