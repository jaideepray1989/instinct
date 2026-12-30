"""Export independent inference and grading packets, without making network calls."""

import argparse
import json
from pathlib import Path

from core.memory.knowledge import Knowledge, _load

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
DIAG = HERE / "diagnostics"


def write_once(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=1, ensure_ascii=False, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise ValueError(f"Packet changed: {path}. Use a different output folder.")
        return
    path.write_text(text, encoding="utf-8")


def grading_packet(resolved, gold):
    cases = {}
    for q, row in resolved.items():
        sources = [
            {k: v for k, v in r.items() if k not in ("pairs", "source", "url")}
            for r in row["evidence"].values()
        ]
        cases[q] = {
            "question": row["question"],
            "rubric": gold[q]["rubric"],
            "response": row["answer"],
            "check": row["check"],
            "status": row["status"],
            "cited_records": sources,
        }
    return {
        "instructions": (DIAG / "grader.txt").read_text(encoding="utf-8"),
        "cases": cases,
    }


def export(folder, stage):
    kb = Knowledge.load(DATA)
    bank = _load(DIAG / "questions.json")
    for i, start in enumerate(range(0, len(bank), 25)):
        keys = list(bank)[start : start + 25]
        req = kb.request({key: bank[key]["query"] for key in keys})
        write_once(folder / f"r{i}/packet.json", req)
        if stage == "recall":
            continue
        selection = _load(folder / f"r{i}/output.json")
        reviewed = kb.review(req, selection)
        write_once(folder / f"f{i}/packet.json", reviewed)
        if stage == "reflect":
            continue
        response = _load(folder / f"f{i}/output.json")
        resolved = kb.resolve(req, selection, reviewed, response)
        write_once(folder / f"g{i}/packet.json", grading_packet(resolved, bank))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("recall", "reflect", "grade"))
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    export(args.folder, args.stage)


if __name__ == "__main__":
    main()
