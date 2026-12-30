"""Reviewed slate rankers with a shared comparison to the strongest rival."""

from ..ranked_blocks.dnn import BLOCKS as RANKED
from ..reserve import ReviewedBlock

# Keep a linear signal for large differences. The bounded second channel
# gives the head additional resolution near the leading item. Tied leaders
# each face a rival of equal value, independent of the topk index order.
_COMPARE = """
        first, second = value.topk(2, dim=1).values.split(1, dim=1)
        rival = torch.where(value == first, second, first)
        gap = value - rival
        relative = value - value.mean(1, keepdim=True)
        features = torch.cat((relative, gap / (1 + gap.abs())), -1)
        return self.readout(self.expand(features)).squeeze(-1)
"""


BLOCKS = {
    "discovery.dnn.catalog-center": (
        ReviewedBlock(
            card="deepsets",
            name="consensus_radius_margin",
            description=(
                "Pool the slate center and mean squared radius. Learn how far to "
                "shift the center along the pooled contrast between inner and outer "
                "items. Compare each squared distance with the average and with "
                "the closest rival's distance to the shifted center."
            ),
            source="""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.shift = nn.Parameter(torch.zeros(()))
        self.expand = nn.Linear(2, 128, bias=False)
        self.readout = nn.Linear(128, 1, bias=False)
        nn.init.zeros_(self.readout.weight)

    def forward(self, x):
        a = x[..., 4:]
        delta = a - a.mean(1, keepdim=True)
        radius = delta.square().sum(-1, keepdim=True)
        scale = radius.mean(1, keepdim=True)
        contrast = (scale - radius) / (scale + radius).clamp_min(1e-6)
        offset = (contrast * delta).mean(1, keepdim=True)
        moved = delta - self.shift.tanh() * offset
        value = -moved.square().sum(-1, keepdim=True)
"""
            + _COMPARE,
        ),
    ),
    "discovery.dnn.compatibility": RANKED["discovery.dnn.compatibility"],
    "discovery.dnn.distinctiveness": RANKED["discovery.dnn.distinctiveness"],
    "discovery.dnn.scarcity": (
        ReviewedBlock(
            card="deepsets",
            name="crowding_scaled_lead",
            description=(
                "Average proximity to each attribute leader over the slate. Learn "
                "how relative crowding scales the signed lead over the best rival, "
                "preserving the sign of each lead. Learn a separate quality term "
                "before comparing the resulting scores with their strongest rivals."
            ),
            source="""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.crowding = nn.Parameter(torch.zeros(()))
        self.quality = nn.Linear(1, 1, bias=False)
        nn.init.zeros_(self.quality.weight)
        self.expand = nn.Linear(2, 128, bias=False)
        self.readout = nn.Linear(128, 1, bias=False)
        nn.init.zeros_(self.readout.weight)

    def forward(self, x):
        a = x[..., 4:]
        best, second = a.topk(2, dim=1).values.split(1, dim=1)
        rival = torch.where(a == best, second, best)
        density = (a - best).exp().mean(1, keepdim=True)
        typical = density.mean(-1, keepdim=True)
        contrast = (density - typical) / (density + typical).clamp_min(1e-6)
        lead = (a - rival) * (1 + self.crowding.tanh() * contrast)
        quality = a.sum(-1, keepdim=True) / (a.size(-1) ** 0.5)
        value = lead.amax(-1, keepdim=True) + self.quality(quality)
"""
            + _COMPARE,
        ),
    ),
    "discovery.dnn.specialist": (
        ReviewedBlock(
            card="dcn",
            name="contested_peak_support",
            description=(
                "Cross the mean of nonpeak signed matches with proximity to the "
                "slate's strongest match. Learn how much background agreement "
                "matters overall and in close contests. Compare the adjusted peak "
                "with the best competing item."
            ),
            source="""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.support = nn.Linear(2, 1, bias=False)
        nn.init.zeros_(self.support.weight)
        self.expand = nn.Linear(2, 128, bias=False)
        self.readout = nn.Linear(128, 1, bias=False)
        nn.init.zeros_(self.readout.weight)

    def forward(self, x):
        q, a = x.chunk(2, -1)
        match = q * a
        peak = match.amax(-1, keepdim=True)
        rest = (match.sum(-1, keepdim=True) - peak) / (match.size(-1) - 1)
        behind = peak.amax(1, keepdim=True) - peak
        proximity = (1 + behind).reciprocal()
        value = peak + self.support(torch.cat((rest, rest * proximity), -1))
"""
            + _COMPARE,
        ),
    ),
    "discovery.dnn.substitutes": (
        ReviewedBlock(
            card="dcn",
            name="concentrated_miss_margin",
            description=(
                "Cross each absolute error with its deviation from the item's mean "
                "error. Normalize the sum by total error plus one so a learned "
                "concentration penalty can distinguish equal totals. Use a bounded "
                "margin against the best substitute alongside the relative distance."
            ),
            source="""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.concentration = nn.Parameter(torch.zeros(()))
        self.expand = nn.Linear(2, 128, bias=False)
        self.readout = nn.Linear(128, 1, bias=False)
        nn.init.zeros_(self.readout.weight)

    def forward(self, x):
        q, a = x.chunk(2, -1)
        error = (q - a).abs()
        total = error.sum(-1, keepdim=True)
        deviation = error - error.mean(-1, keepdim=True)
        spread = (error * deviation).sum(-1, keepdim=True) / (1 + total)
        value = -(total + self.concentration.tanh() * spread)
"""
            + _COMPARE,
        ),
    ),
    "discovery.dnn.veto": (
        ReviewedBlock(
            card="deepsets",
            name="remaining_requirement_margin",
            description=(
                "Pool signed slack and shortfalls across requirements after removing "
                "one weakest requirement. Learn how each remaining average modifies "
                "the weakest slack. Compare the adjusted bottleneck against the "
                "best rival and the slate average."
            ),
            source="""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.support = nn.Linear(2, 1, bias=False)
        nn.init.zeros_(self.support.weight)
        self.expand = nn.Linear(2, 128, bias=False)
        self.readout = nn.Linear(128, 1, bias=False)
        nn.init.zeros_(self.readout.weight)

    def forward(self, x):
        q, a = x.chunk(2, -1)
        slack = a - q
        floor = slack.amin(-1, keepdim=True)
        count = slack.size(-1) - 1
        rest = (slack.sum(-1, keepdim=True) - floor) / count
        short = (-slack).relu().sum(-1, keepdim=True)
        other_short = (short - (-floor).relu()) / count
        value = floor + self.support(torch.cat((rest, other_short), -1))
"""
            + _COMPARE,
        ),
    ),
}
