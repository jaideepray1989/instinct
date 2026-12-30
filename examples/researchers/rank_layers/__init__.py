"""Experimental ranking layers for one challenger from expanded ranked memory.

The layer is part of the researcher's implementation. Its citation stays distinct
from the four plan-aware retrieval slots. A layer never authorizes a block on its own.
"""

import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from core.memory.records import encode

from .. import agent, expanded_ranked

# Freeze only the two implementation references, including limits and controls.
_LAYERS = {
    "dnn": (
        "ds-softsort-anchor",
        "3f6c34a505985e08ed7ae44af0e27cfe68e37ab582c0acc8a1c4666541d3b43d",
    ),
    "gr": (
        "gh-explore-mask",
        "ab7a5c2bcdd122fc891b6c8ff96fb96554083cc39ef89a8bcb50a316dc5b6587",
    ),
}


def _reference(family, data):
    record_id, expected = _LAYERS[family]
    records = json.loads((Path(data) / "mechanisms.json").read_text(encoding="utf-8"))
    found = [r for r in records if r["id"] == record_id]
    if len(found) != 1 or sha256(encode(found[0]).encode()).hexdigest() != expected:
        raise ValueError(f"Missing or changed implementation reference {record_id}")
    return found[0]


def implementation(task_id, *, data=expanded_ranked.DATA):
    """Build a local experiment from trusted code and a pinned paper reference."""
    from . import dnn, gr

    (base,) = expanded_ranked.implementations(task_id)
    family = task_id.split(".")[1]
    ref = _reference(family, data)
    block = (dnn if family == "dnn" else gr).block(task_id)
    if (
        block.card != base.card
        or block.name == base.name
        or block.source == base.source
    ):
        raise ValueError("Expected a distinct implementation under the original card")
    description = (
        f"{block.description.rstrip('.')}. "
        f"The layer uses {ref['id']} from {ref['title']} ({ref['url']}, {ref['locator']}). "
        f"{ref['operator']} "
        f"{ref['risk']} The combined architecture is a local hypothesis."
    )
    return replace(block, description=description)


def run(task_id, *, reader, decide, draft, data=expanded_ranked.DATA):
    """Use one implementation, the original relevance checks and one anonymous vote."""
    from .. import agent_run

    return agent_run.run(
        task_id,
        policy=agent.STABLE,
        memory=expanded_ranked.memory(reader, data=data),
        draft=draft,
        decide=decide,
        reviewed_blocks=(implementation(task_id, data=data),),
    )
