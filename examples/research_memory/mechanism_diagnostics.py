"""Recompute the independent reader metrics from the archived evidence decisions."""

import json
from collections import Counter
from pathlib import Path

from core.memory.knowledge import _load
from core.memory.mechanisms import (
    MechanismMemory,
    checked_response,
    fingerprint,
    read_records,
)

BASE = Path(__file__).resolve().parent
CHECKS = BASE / "mechanism_checks"
DATA = BASE / "data/mechanisms.json"


def replay():
    panel = _load(CHECKS / "panel.json")
    records = read_records(DATA)
    cases = panel["cases"]
    if (
        panel["snapshot"] != fingerprint(records)
        or len({c["id"] for c in cases}) != 144
        or len({c["question"] for c in cases}) != 144
        or Counter(len(c["gold"]) for c in cases) != {0: 20, 1: 112, 2: 12}
    ):
        raise ValueError("Invalid panel or changed mechanism snapshot")
    rows = []
    active = {}

    def reader(packet):
        info = packet["questions"]["q"]
        if info["question"] != active["question"]:
            raise ValueError("Reader question changed")
        active["hints"] = info["suggestions"]
        return {"q": active["selected"]}

    memory = MechanismMemory(DATA, reader)
    for c in cases:
        active = dict(c)
        q = c["question"]
        token = memory.recall(q, family=c["family"])
        gold = set(c["gold"])
        choices = c["evidence"]
        if (
            not gold <= set(choices.values())
            or len(choices) <= len(gold)
            or any(records[k]["family"] != c["family"] for k in choices.values())
        ):
            raise ValueError("Invalid reflection control set")
        reflection = checked_response(
            c["reflection"], {k: records[v] for k, v in choices.items()}
        )
        citations = {choices[k] for k in reflection["evidence"]}
        selected = set(token.ids)
        grades = {
            k: c["grade"][k] for k in ("correct", "grounded", "risk", "actionable")
        }
        if not all(type(v) is bool for v in grades.values()):
            raise ValueError("Invalid adjudication")
        rows.append(
            {
                "family": c["family"],
                "part": c["id"].split("-")[0],
                "references": len(gold),
                "returned": len(selected),
                "tp": len(selected & gold),
                "lex": len(gold & set(active["hints"])),
                "hits": len(gold & set(token.top_ten)),
                "exact": gold == selected,
                "unsupported": not gold,
                "abstentions": not gold and not selected,
                "cited": len(citations),
                "hit_cited": len(citations & gold),
                "citation_exact": citations == gold,
                "strict": citations == gold and all(grades.values()),
                **grades,
            }
        )
    summary = {}
    for subset in ("all", "dnn", "gr", "ds", "dx", "gh", "gg"):
        cases = [x for x in rows if subset in ("all", x["family"], x["part"])]
        count = Counter()
        for x in cases:
            count.update({k: v for k, v in x.items() if k not in ("family", "part")})
        summary[subset] = {
            "n": len(cases),
            **{
                k: count[k]
                for k in ("references", "returned", "tp", "unsupported", "abstentions")
            },
            "lexical_recall10": count["lex"] / count["references"],
            "recall10": count["hits"] / count["references"],
            "precision": count["tp"] / count["returned"],
            "recall": count["tp"] / count["references"],
            "citation_precision": count["hit_cited"] / count["cited"],
            "citation_recall": count["hit_cited"] / count["references"],
            **{
                k: count[k] / len(cases)
                for k in (
                    "exact",
                    "citation_exact",
                    "correct",
                    "grounded",
                    "risk",
                    "actionable",
                    "strict",
                )
            },
        }
    if summary != _load(CHECKS / "metrics.json"):
        raise ValueError("Archived metrics disagree with replay")
    return summary


if __name__ == "__main__":
    print(json.dumps(replay()["all"], indent=2))
