"""Offer a shared, optional SoftSort calibration before each ranked DNN scorer."""

from ..ranked_blocks.dnn import BLOCKS
from ..reserve import ReviewedBlock

_LAYER = """

class Correction(Scorer):
    def __init__(self):
        super().__init__()
        self.rank_gate = nn.Parameter(torch.zeros(()))

    def calibrate(self, item):
        mean = item.mean(1, keepdim=True)
        delta = item - mean
        root_n = item.size(1) ** 0.5
        spread = delta.norm(dim=1, keepdim=True) / root_n
        z = (delta / spread.clamp_min(1e-4)).transpose(1, 2)

        # Each row assigns one sorted value to the original items on this axis.
        anchors = z.sort(-1).values
        distance = (anchors.unsqueeze(-1) - z.unsqueeze(-2)).abs()
        assignment = (-distance / 0.25).softmax(-1)
        positions = torch.linspace(
            -1, 1, item.size(1), dtype=item.dtype, device=item.device
        )
        mass = assignment.sum(-2).clamp_min(1e-8)
        rank = (assignment * positions[:, None]).sum(-2) / mass

        # Soft assignments shrink the spread. Restore it separately on each axis.
        centered = (rank - rank.mean(-1, keepdim=True)).transpose(1, 2)
        rank_spread = centered.norm(dim=1, keepdim=True) / root_n
        equivalent = mean + spread * (centered / rank_spread.clamp_min(1e-4))
        return item + self.rank_gate.tanh() * (equivalent - item)

    def forward(self, x):
        query, item = x.chunk(2, -1)
        return super().forward(torch.cat((query, self.calibrate(item)), -1))
"""


def block(task_id: str) -> ReviewedBlock:
    """Reuse the reviewed scorer and preserve its readout for both attachments."""
    (base,) = BLOCKS[task_id]
    return ReviewedBlock(
        card=base.card,
        name="softsort_" + base.name,
        description=(
            "Use ds-softsort-anchor to assign sorted values to items on each "
            "attribute. As a local adaptation, restore the soft percentiles to "
            "the original mean and spread, then learn one bounded adjustment "
            "toward or away from them. Start at the raw values and leave the "
            "query unchanged. " + base.description
        ),
        source=base.source.replace("class Correction(", "class Scorer(", 1) + _LAYER,
    )
