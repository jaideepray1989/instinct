"""Optional low-capacity rankers and validation stability checks for Hard Discovery."""

from .. import ranked_blocks
from . import dnn, gr

BLOCKS = {**ranked_blocks.BLOCKS, **dnn.BLOCKS, **gr.BLOCKS}
REVISED = frozenset(t for t in BLOCKS if BLOCKS[t] != ranked_blocks.BLOCKS[t])

_REVIEW = """
Estimate whether a narrow validation advantage will survive a new sample and
two different initializations. Compare the effective number of independently
learned scoring directions, the scale of each direction and the nuisance
features inherited from a parent. A wide linear projection followed by a
linear head is still linear. If two plans cover the same signals, prefer the
simplest stable ranking direction. A parent can help when it contributes a
distinct useful signal. Check signed margins and tied items for slates, and
whether visits stay paired with their item and duplicates are combined for
retrieval. A finalist whose validation gain relies heavily on one seed may
be discarded. Explain the main transfer risk for the chosen option."""


def reviewer(task_id, decide):
    """Give the anonymous ranker extra transfer criteria on the revised menus."""
    if task_id not in REVISED:
        return decide

    def review(request):
        if request["stage"] != "review":
            raise ValueError("Expected a ranking request")
        return decide(dict(request, instructions=request["instructions"] + _REVIEW))

    return review
