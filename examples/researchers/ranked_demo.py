"""Replay the normalized-load decisions and train six public experiments offline.

Only run this trusted example from a reviewed checkout. The bundled drafts
contain executable Python. No model service or held-out scores are used.
"""

import json
from pathlib import Path

import torch

from benchmark.autoresearch import study
from core.memory.research import ResearchMemory

from . import agent, agent_run, ranked_blocks

TASK = "discovery.tabular.normalized-load"
FIXTURE = Path(__file__).parent / "results/ranked_memory/normalized-load.json"


def review_context(packet):
    """Bind this vote to its programs and qualitative history across CPU refits."""
    state = packet["state"]
    return {
        "problem": state["problem"],
        "leader": state["leader"]["trial"],
        "programs": state["programs"],
        "outcomes": [row["outcome"] for row in state["observations"]],
        "fixed_lead": agent.program_key(packet["fixed_lead"]),
        "training_observations": packet["training_observations"],
        "candidates": {
            label: agent.program_key(source)
            for label, source in packet["candidates"].items()
        },
    }


def demo():
    """Use recorded plans and reader replies, then lock the fresh validation winner."""
    case = json.loads(FIXTURE.read_text(encoding="utf-8"))

    def draft(task_id, released):
        # The released history includes the incumbent before any new edits.
        if task_id != TASK or task_id != case["task"] or len(released) not in (1, 3, 5):
            raise ValueError("Expected a normalized-load draft pair")
        start = len(released) - 1
        return case["drafts"][start : start + 2]

    def reader(packet):
        stage = "recall" if "directory" in packet else "reflect"
        reply = case["reader"][stage]
        if study.digest(packet) != reply["request"]:
            raise ValueError(f"Unrecognized {stage} request")
        return reply["response"]

    def decide(packet):
        stage = packet["stage"]
        if stage == "review" and review_context(packet) != case["context"]:
            raise ValueError("Cannot reuse this ranking for a changed review")
        return case[stage]

    return agent_run.run(
        TASK,
        policy=agent.STABLE,
        memory=ResearchMemory(agent_run.DATA, reader),
        draft=draft,
        decide=decide,
        reviewed_blocks=ranked_blocks.BLOCKS[TASK],
    )


def main():
    torch.set_num_threads(1)
    result = demo()
    opening, _, final = result["decisions"]
    if "review" not in final:
        raise RuntimeError(f"Replay stopped. {opening['reason']}. {final['reason']}")
    print(TASK, agent.STABLE)
    print("Opening proposals passing checks", ", ".join(opening["probes"]))
    for label in final["review"]["order"]:
        print(label, final["labels"][label], final["review"]["reasons"][label])
    print("Sixth experiment", final.get("winner", "backup"))
    session = result["run"]
    for edit, row in enumerate(session["trials"][1:]):
        label = f"Edit {edit}" if edit else "Incumbent"
        print(f"{label:10}  validation RMSE {row['validation']['score']:.6f}")
    print("Selected edit", session["lock"]["selected"] - 2)


if __name__ == "__main__":
    main()
