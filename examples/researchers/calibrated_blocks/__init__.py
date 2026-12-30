"""Optional plan-aware ranked bank with revised DNN, GR and set operators.

Use BLOCKS[task_id] as reviewed_blocks with agent.STABLE. Each task retains
its original number of proposals and paper IDs. The particular implementations
are local hypotheses for known tasks, separate from the paper evidence.
"""

from .. import ranked_blocks
from . import dnn, gr, sets

BLOCKS = {**ranked_blocks.BLOCKS, **dnn.BLOCKS, **gr.BLOCKS, **sets.BLOCKS}
REVISED = frozenset(t for t in BLOCKS if BLOCKS[t] != ranked_blocks.BLOCKS[t])
