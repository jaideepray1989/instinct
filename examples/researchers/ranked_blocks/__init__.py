"""Frozen, reviewed architecture inputs for the 35 public research tasks.

Pass the relevant tuple to agent_run.run as reviewed_blocks. These are examples
of local hypotheses designed for known tasks. The memory reader never sees
this code or the outcomes, and the live ranker chooses among eligible programs.
"""

from . import dnn, gr, sets, slm, tabular

BLOCKS = {
    **dnn.BLOCKS,
    **gr.BLOCKS,
    **sets.BLOCKS,
    **slm.BLOCKS,
    **tabular.BLOCKS,
}
