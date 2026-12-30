"""Recompute source precision/recall, abstention and strict reflection on fixed responses."""

import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from statistics import mean

from core.memory.knowledge import Knowledge, _load
from core.memory.records import encode

HERE = Path(__file__).resolve().parent
DIAG = HERE / "diagnostics"
ROOT = HERE.parents[1]
METHODS = ("bm25", "recall", "citations")


# The design manifest identifies the source at collection time. The optional
# literature loader preserves the archived packets. Pin both its source and
# the packets generated with the original loader at a3a8222.
ORIGINAL_LOADER = "2d90c8ba434ceec22ae09cc39dc90d06124ed46d7e02a88b8bd97471bd6912c9"
REPLAY_LOADER = "eda39e23740d7c683280ffc6277082f8250f1947c7e96c890049b11bb7a1b9e8"
ARCHIVED_PACKETS = "c9e13fe50dec2b0e340fe443b5798966f16d808598255bc5b7673ef0ab515148"


def verify():
    expected = {
        "design": [
            ROOT / "core/memory/knowledge.py",
            HERE / "data/cards.json",
            HERE / "data/comparisons.json",
            DIAG / "protocol.md",
            DIAG / "grader.txt",
        ],
        "panel": [DIAG / "questions.json"],
    }
    expected.update(
        {phase: [DIAG / f"{phase}.json"] for phase in ("recall", "reflect", "grade")}
    )
    for phase, required in expected.items():
        entries = (DIAG / f"{phase}.sha256").read_text(encoding="utf-8").splitlines()
        if [r.partition("  ")[2] for r in entries] != [
            str(p.relative_to(ROOT)) for p in required
        ]:
            raise ValueError(f"Unexpected manifest for {phase}")
        for row in entries:
            digest, name = row.split("  ", 1)
            path = (ROOT / name).resolve()
            if name == "core/memory/knowledge.py":
                if digest != ORIGINAL_LOADER:
                    raise ValueError("Changed original reader manifest")
                digest = REPLAY_LOADER
            if (
                not path.is_relative_to(ROOT)
                or hashlib.sha256(path.read_bytes()).hexdigest() != digest
            ):
                raise ValueError(f"Changed frozen input: {name}")


def match(gold, selected):
    a, b = set(gold), set(selected)
    return (len(a & b), len(b - a), len(a - b))


def ratio(x, y):
    return x / y if y else 0.0


def retrieval(rows, method):
    hits, added, missed = map(sum, zip(*(r["counts"][method] for r in rows)))
    supported = [r["counts"][method] for r in rows if r["gold"]]
    return {
        "tp": hits,
        "fp": added,
        "fn": missed,
        "precision": ratio(hits, hits + added),
        "recall": ratio(hits, hits + missed),
        "macro_precision": mean(ratio(t, t + f) for t, f, _ in supported)
        if supported
        else None,
        "macro_recall": mean(t / (t + m) for t, _, m in supported)
        if supported
        else None,
        "exact": sum(r["counts"][method][1:] == (0, 0) for r in rows),
    }


def summarize(rows):
    result = {k: retrieval(rows, k) for k in METHODS}
    result.update(
        n=len(rows),
        graded_pass=sum(r["graded_pass"] for r in rows),
        strict_pass=sum(r["strict_pass"] for r in rows),
        unsupported=sum(not r["gold"] for r in rows),
        empty_on_unsupported=sum(not r["gold"] and not r["citations"] for r in rows),
        correct_abstentions=sum(
            not r["gold"] and not r["citations"] and r["graded_pass"] for r in rows
        ),
        false_abstentions=sum(bool(r["gold"]) and not r["citations"] for r in rows),
    )
    return result


def intervals(rows):
    """Resample questions, keeping citations, decisions and grades paired."""
    rng = random.Random(1937)
    draws = {
        k: []
        for k in (
            "precision",
            "recall",
            "citation_precision",
            "citation_recall",
            "strict_pass",
            "graded_pass",
        )
    }
    obs = [
        (
            *r["counts"]["recall"],
            *r["counts"]["citations"],
            r["strict_pass"],
            r["graded_pass"],
        )
        for r in rows
    ]
    for _ in range(10000):
        t, x, m, u, y, n, h, g = map(sum, zip(*rng.choices(obs, k=len(rows))))
        for key, v in zip(
            draws,
            (
                ratio(t, t + x),
                ratio(t, t + m),
                ratio(u, u + y),
                ratio(u, u + n),
                h / len(rows),
                g / len(rows),
            ),
            strict=True,
        ):
            draws[key].append(v)
    return {key: [sorted(vals)[249], sorted(vals)[9749]] for key, vals in draws.items()}


def validate_panel(gold, kb):
    paper_ids = set(_load(HERE / "data/cards.json"))
    contexts = {kb.record(f"H{i:03}")["source"] for i in range(1, 256)}
    types = {
        "mechanism": 66,
        "application": 34,
        "comparison": 30,
        "history": 40,
        "unsupported": 30,
    }
    if (
        set(gold) != {f"Q{i:03}" for i in range(1, 201)}
        or Counter(r["kind"] for r in gold.values()) != types
    ):
        raise ValueError("Unexpected diagnostic panel")
    if len({r["query"].casefold().strip() for r in gold.values()}) != len(gold):
        raise ValueError("Duplicate questions")
    distribution = Counter()
    concepts = set()
    for k, row in gold.items():
        ids = row["ids"]
        kind = row["kind"]
        if (
            set(row) != {"query", "ids", "kind", "author", "rubric", "family"}
            or row["family"]
            not in (
                "dnn",
                "slm",
                "vision",
                "temporal",
                "sets",
                "tabular",
                "gr",
                "cross",
            )
            or not row["query"].strip()
            or not row["rubric"].strip()
            or not isinstance(ids, list)
            or len(ids) != len(set(ids))
            or not set(ids) <= (contexts if kind == "history" else paper_ids)
            or (not ids) != (kind == "unsupported")
            or (kind in ("mechanism", "application") and len(ids) != 1)
            or (kind == "comparison" and len(ids) < 2)
        ):
            raise ValueError(f"Invalid labeled question {k}")
        distribution[len(ids)] += 1
        if kind == "mechanism":
            concepts.update(ids)
    if distribution != {0: 30, 1: 130, 2: 34, 3: 6} or concepts != paper_ids:
        raise ValueError("Changed coverage")


def fresh_outputs(folder, bank):
    from .packets import export as export_packets

    for stage in ("r", "f", "g"):
        for i in range(8):
            if not (folder / f"{stage}{i}/packet.json").is_file():
                raise ValueError("Missing input packet")
    export_packets(folder, "grade")
    for stage in ("r", "f", "g"):
        combined = {}
        for i in range(8):
            data = _load(folder / f"{stage}{i}/output.json")
            if set(data) != set(list(bank)[25 * i : 25 * i + 25]):
                raise ValueError(f"Batch {stage}{i} is incomplete")
            combined.update(data)
        yield combined


def replay(fresh=None):
    verify()
    kb = Knowledge.load(HERE / "data")
    gold, recall, reflect, grades = (
        _load(DIAG / f"{k}.json") for k in ("questions", "recall", "reflect", "grade")
    )
    if not (
        len(gold) == 200
        and gold.keys() == recall.keys() == reflect.keys() == grades.keys()
    ):
        raise ValueError("Incomplete diagnostic")
    validate_panel(gold, kb)
    if fresh is not None:
        recall, reflect, grades = fresh_outputs(fresh, gold)
    questions = {k: r["query"] for k, r in gold.items()}
    packets = hashlib.sha256()
    baseline = kb.lexical(questions)
    rows = []
    for start in range(0, len(gold), 25):
        keys = list(questions)[start : start + 25]
        p = kb.request({k: questions[k] for k in keys})
        s = {k: recall[k] for k in keys}
        review = kb.review(p, s)
        packets.update(encode([p, review]).encode())
        answers = kb.resolve(p, s, review, {k: reflect[k] for k in keys})
        for k, r in answers.items():
            targets = gold[k]["ids"]
            if len(set(targets)) != len(targets):
                raise ValueError("Repeated target")
            row = {
                "id": k,
                "kind": gold[k]["kind"],
                "family": gold[k]["family"],
                "query": questions[k],
                "gold": targets,
                "bm25": [kb.record(t)["source"] for t in baseline[k]],
                "recall": [kb.record(t)["source"] for t in s[k]],
                "citations": [v["source"] for v in r["evidence"].values()],
            }
            row["counts"] = {m: match(targets, row[m]) for m in METHODS}
            g = grades[k]
            if type(g["pass"]) is not bool or not g["reason"].strip():
                raise ValueError(f"Invalid grade {k}")
            row.update(
                graded_pass=g["pass"],
                strict_pass=g["pass"]
                and all(
                    row["counts"][m][1:] == (0, 0) for m in ("recall", "citations")
                ),
                answer=r["answer"],
                check=r["check"],
                rubric=gold[k]["rubric"],
                grade_reason=g["reason"],
                evidence=r["evidence"],
            )
            rows.append(row)
    stats = {
        "snapshot": kb.snapshot,
        "overall": summarize(rows),
        "ci95": intervals(rows),
    }
    for field in ("kind", "family"):
        stats[field] = {
            label: summarize([r for r in rows if r[field] == label])
            for label in sorted({r[field] for r in rows})
        }
    if fresh is None and packets.hexdigest() != ARCHIVED_PACKETS:
        raise ValueError("Changed archived reader packets")
    return rows, stats


def export(rows, stats, dest):
    dest.mkdir(parents=True, exist_ok=True)
    for title, body in (("summary", stats), ("traces", rows)):
        (dest / f"{title}.json").write_text(
            json.dumps(body, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    with (dest / "queries.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=[k for k in rows[0] if k not in ("counts", "evidence")]
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: "; ".join(row[k]) if isinstance(row[k], list) else row[k]
                    for k in writer.fieldnames
                }
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--fresh", type=Path, help="Grade a completed folder of new reader packets"
    )
    args = parser.parse_args()
    rows, stats = replay(args.fresh)
    if args.out:
        export(rows, stats, args.out)
    print(json.dumps(stats["overall"], indent=2))


if __name__ == "__main__":
    main()
