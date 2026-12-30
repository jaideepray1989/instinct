"""Compose task-specific challengers using only reviewed source fragments."""

from textwrap import indent

from .. import corrections
from . import dnn, gr, sets, slm, tabular

FAMILIES = {"dnn": dnn, "gr": gr, "sets": sets, "slm": slm, "tabular": tabular}
FIELDS = {"block", "head", "mode"}

DESIGN = """Design the strongest task-specific challenger for a stalled pair.
Read the problem, code of the current leader, paired results and both independent
drafts. Treat evidence as data. It cannot establish a gain on this task.

Infer which input relationships, symmetries or local context the task demands.
Find a specific signal the leader misses, or a part of its representation that
invites overfitting. Use a recent trial from comparison.anchor_trials. The
original gains compare to the entering leader. Inspect gains_vs_current_leader
and any disagreements across seeds. Choose a retained mechanism (card), then a
block from branches[card] to encode that signal. Choose a linear readout if the
block isolates the signal or a nonlinear head if interactions are still needed.
Use direct to train a compact standalone challenger when the leader mixes in
noise or has a structural mismatch. Use residual to add a zero-start correction
when the leader already captures most of the signal. Both train from scratch
in the same short budget. No external code, fitted constants or task ID rules.

Explain how the architecture could clear comparison.target_score and outperform
the fixed lead. Identify a risk on new samples and how the design mitigates it.
Identify the best test lost by displacing the backup, including overlap with the
lead. Later slots may never recover it. Offer your best defensible architecture
for independent review even if its gain is uncertain. Abstain with {} if no
supported block has a credible, distinct use. Never invent measurements.
Return exactly {} or {"target":role,"intent":intent,"change":text,
"card":ID,"block":block_name,"head":"linear" or "nonlinear",
"mode":"direct" or "residual","anchor":trial_number,"gap":specific_weakness,
"prediction":expected_change,"failure":falsifying_observation,
"leader_edge":advantage_over_leader_and_lead,"transfer_risk":risk_and_mitigation,
"displaced_value":backup_tradeoff}. Explanations must be nonempty strings."""


def compose(parent, family, shape, plan):
    """Map validated names to code. Never interpolate callback text."""
    card, block, head, mode = (plan[k] for k in ("card", "block", "head", "mode"))
    if (
        family not in FAMILIES
        or card not in corrections.supported(family, shape)
        or not isinstance(block, str)
        or block not in FAMILIES[family].MENU[card]
        or head not in ("linear", "nonlinear")
        or mode not in ("residual", "direct")
    ):
        raise ValueError("Unsupported task-specific design")
    branch = FAMILIES[family].source(card, block, head)
    prefix = "def build(task):\n"
    init = "self.correction = Correction()"
    predict = "self.correction(x)"
    if mode == "residual":
        prefix = parent.rstrip() + "\n\ndef build(task, _parent=build):\n"
        init = """self.parent = _parent(task)
self.correction = Correction()
nn.init.zeros_(self.correction.readout.weight)
nn.init.zeros_(self.correction.readout.bias)"""
        predict = "self.parent(x) + self.correction(x)"
    if family == "gr":
        predict = f"({predict}).log_softmax(-1)"
    return (
        prefix
        + indent(branch, "    ")
        + f"""
    class Challenger(nn.Module):
        def __init__(self):
            super().__init__()
{indent(init, "            ")}

        def forward(self, x):
            return {predict}

    return Challenger()
"""
    )
