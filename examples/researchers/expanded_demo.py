"""Train six edits using recorded, input-bound decisions from the full library.

Run from a trusted checkout. The fixture contains executable architecture code.
No external model, private refits or evaluation results are needed.
"""

import json
from pathlib import Path

import torch

from benchmark.autoresearch import study

from .expanded_ranked import run

FIXTURE = Path(__file__).parent / "results/expanded_ranked/demo.json"


def demo():
    case = json.loads(FIXTURE.read_text(encoding="utf-8"))
    calls = []

    def draft(task_id, released):
        if task_id != case["task"] or len(released) not in (1, 3, 5):
            raise ValueError("Unexpected research trajectory")
        start = len(released) - 1
        return case["drafts"][start : start + 2]

    def replay(stage, packet):
        entry = case[stage]
        if study.digest(packet) != entry["request"]:
            raise RuntimeError(f"Recorded {stage} decision does not match these inputs")
        calls.append(stage)
        return entry["response"]

    def reader(packet):
        return replay("recall" if "questions" in packet else "reflect", packet)

    def decide(packet):
        return replay(packet["stage"], packet)

    result = run(case["task"], reader=reader, decide=decide, draft=draft)
    if calls != ["recall", "reflect", "adapt", "filter", "review"]:
        raise RuntimeError(f"Incomplete replay. Observed {calls}")
    return result


def main():
    torch.set_num_threads(1)
    example = demo()
    opening, _, final = example["decisions"]
    session = example["run"]
    print(session["task"])
    print("Retained evidence", ", ".join(opening["reflection"]["evidence"]))
    print(opening["reflection"]["answer"])
    print("Sixth experiment", final.get("winner", "backup"))
    print(final["reason"])
    for i, row in enumerate(session["trials"][1:]):
        name = f"Edit {i}" if i else "Incumbent"
        print(f"{name:10} validation {row['validation']['score']:.6f}")
    print("Selected edit", session["lock"]["selected"] - 2)


if __name__ == "__main__":
    main()
