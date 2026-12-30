"""Reviewed, low-dimensional alternatives for DNN ranking and generative retrieval.

All implementations are local architectural hypotheses. The cited records explain
ingredients, not the performance or authorship of the combined models.
"""

from .. import agent, expanded_ranked
from .dnn import BLOCKS as DNN
from .gr import BLOCKS as GR

BLOCKS = {**DNN, **GR}


def implementations(task_id):
    """Choose between two implementations of the same reviewed mechanism."""
    (original,) = expanded_ranked.implementations(task_id)
    (specialist,) = BLOCKS[task_id]
    if original.card != specialist.card or original.name == specialist.name:
        raise ValueError("The alternatives must be distinct and share their anchor")
    return original, specialist


def run(task_id, *, reader, decide, draft, data=expanded_ranked.DATA):
    """Use the expanded library once. Let the agent select a single implementation.

    The reviewer is shown at most two compiled proposals and the backup. All
    trial programs, including drafts, must come from a trusted source.
    """
    from .. import agent_run

    return agent_run.run(
        task_id,
        policy=agent.STABLE,
        memory=expanded_ranked.memory(reader, library="combined", data=data),
        draft=draft,
        decide=decide,
        reviewed_blocks=implementations(task_id),
    )
