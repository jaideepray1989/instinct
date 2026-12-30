"""Rank the sixth experiment with an explicit choice of evidence and reviewed blocks."""

from pathlib import Path

from core.memory.expanded import ExpandedMemory
from core.memory.research import ResearchMemory

from . import agent, calibrated_blocks, ranked_blocks, transfer_blocks

DATA = Path(__file__).resolve().parents[1] / "research_memory" / "data"


def memory(reader, *, library="combined", data=DATA):
    """Choose a library without changing the evidence interface or default policy."""
    if library == "original":
        return ResearchMemory(data, reader)
    if library == "literature":
        return ResearchMemory(data, reader, supplement=Path(data) / "literature.json")
    if library == "combined":
        return ExpandedMemory(data, reader)
    raise ValueError(f"Unknown evidence library {library!r}")


def implementations(task_id, *, alternatives=False):
    """Offer one operator family per task. Adaptation still chooses one block."""
    if task_id not in ranked_blocks.BLOCKS or task_id.split(".")[1] not in (
        "dnn",
        "gr",
    ):
        raise ValueError("Expected a reviewed DNN or GR task")
    (original,) = ranked_blocks.BLOCKS[task_id]
    if not alternatives:
        return (original,)
    menu = {original.name: original}
    for registry in (calibrated_blocks, transfer_blocks):
        (block,) = registry.BLOCKS[task_id]
        if block.card != original.card or menu.setdefault(block.name, block) != block:
            raise ValueError("Conflicting reviewed implementation")
    return tuple(menu.values())


def run(
    task_id, *, reader, decide, draft, library="combined", alternatives=False, data=DATA
):
    """Run the existing ranked agent on public validation. See the example for callbacks."""
    from . import agent_run

    return agent_run.run(
        task_id,
        policy=agent.STABLE,
        memory=memory(reader, library=library, data=data),
        decide=decide,
        draft=draft,
        reviewed_blocks=implementations(task_id, alternatives=alternatives),
    )
