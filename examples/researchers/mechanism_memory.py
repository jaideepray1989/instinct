"""Plan-aware use of the DNN/GR mechanism library by a ranked researcher."""

import json
from pathlib import Path

from core.memory.mechanisms import MechanismMemory
from core.memory.records import encode, text

from . import agent, planning, reserve

DATA = (
    Path(__file__).resolve().parents[1] / "research_memory" / "data" / "mechanisms.json"
)


def question(state, drafts):
    """Expose both hypotheses and public constraints, never case IDs or code."""
    if (
        state["family"] not in ("dnn", "gr")
        or state["through"] != 2
        or state["observations"]
    ):
        raise ValueError("Expected the DNN or GR opening")
    independent = dict(zip(planning.ROLES, drafts, strict=True))
    context = json.loads(planning.question(state, independent, ()).split("\n", 1)[1])
    return (
        "Which concrete architectural mechanisms could address a missing signal in these "
        "two untested research plans? Identify their shared limitations and a controlled "
        "experiment. Use the available input structure and short training budget. "
        "Select only relevant mechanisms with enough evidence to implement. "
        "The plans are hypotheses, not observed outcomes.\n" + encode(context)
    )


def consult(state, drafts, reader, *, path=DATA):
    memory = MechanismMemory(path, reader)
    recalled = memory.recall(question(state, drafts), family=state["family"])
    return memory.reflect(recalled)


def alternatives(state, drafts, reflection, design):
    """Compose one operator-reviewed implementation. Never invoke the generated code.

    The operator must review the entire proposed source before using a training
    harness. A valid citation alone cannot establish that the code follows it.
    """
    if reflection["question"] != question(state, drafts):
        raise ValueError("Reflection belongs to a different plan")
    if not design:
        return {}
    if not (
        isinstance(design, dict)
        and set(design) == {"target", "hypothesis", "evidence", "source", "record"}
        and all(text(v) for v in design.values())
        and design["target"] in planning.ROLES
    ):
        raise ValueError("Incomplete mechanism transfer")
    key = design["record"]
    record = reflection["evidence"].get(key)
    if not record or record["id"] != key or record["family"] != state["family"]:
        raise ValueError("A candidate needs a retained mechanism from this family")
    block = reserve.ReviewedBlock(
        key, record["name"], design["hypothesis"], design["source"]
    )
    out = {}
    for mode in ("direct", "residual"):
        source = reserve.compose(state, block, mode)
        proof = {
            "paper": {
                "mechanism": record["name"],
                "url": record["url"],
                "basis": record["basis"],
                "title": record["title"],
                "locator": record["locator"],
            },
            "snapshot": reflection["snapshot"],
            "record": key,
            "adaptation": {
                "mode": mode,
                "head": "learned",
                "parent": 2 if mode == "residual" else None,
                "description": design["hypothesis"],
                "program_key": agent.program_key(source),
            },
            "anchor": 2,
            "test": reflection["check"],
        }
        plan = {
            "target": design["target"],
            "card": key,
            "block": block.name,
            "evidence": design["evidence"],
            "mode": mode,
        }
        out[key + "." + mode] = {"source": source, "grounding": proof, "plan": plan}
    return out
