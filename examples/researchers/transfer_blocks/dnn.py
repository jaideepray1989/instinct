"""Shared slate rankers for the transfer study."""

from ..ranked_blocks.dnn import BLOCKS as RANKED
from ..reserve import ReviewedBlock

# Two bias-free linear layers still learn one coefficient per input statistic.
# The wider projection gives the zero-start head several gradient directions
# without introducing an item-specific or attribute-specific scoring rule.
BLOCKS = {
    "discovery.dnn.catalog-center": (
        ReviewedBlock(
            card="deepsets",
            name="pooled_center_power_distance",
            description=(
                "Average item vectors across the slate. Learn a shared distance "
                "exponent around two to control how strongly a single large "
                "deviation from that center affects the item's score."
            ),
            source="""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.order = nn.Parameter(torch.zeros(()))
        self.expand = nn.Linear(1, 128, bias=False)
        self.readout = nn.Linear(128, 1, bias=False)
        nn.init.zeros_(self.readout.weight)

    def forward(self, x):
        a = x[..., 4:]
        deviation = (a - a.mean(1, keepdim=True)).abs()
        p = 2 + self.order.tanh()
        energy = deviation.pow(p).sum(-1, keepdim=True)
        distance = energy.clamp_min(1e-12).pow(p.reciprocal())
        return self.readout(self.expand(distance)).squeeze(-1)
""",
        ),
    ),
    "discovery.dnn.compatibility": RANKED["discovery.dnn.compatibility"],
    "discovery.dnn.distinctiveness": RANKED["discovery.dnn.distinctiveness"],
    "discovery.dnn.scarcity": (
        ReviewedBlock(
            card="deepsets",
            name="slate_scaled_lead_and_quality",
            description=(
                "Pool the slate's mean squared deviation to put all attributes "
                "on one common scale. Learn independent coefficients for the "
                "strongest signed lead over another item and mean item quality. "
                "Tied leaders face an equally strong rival."
            ),
            source="""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.expand = nn.Linear(2, 256, bias=False)
        self.readout = nn.Linear(256, 1, bias=False)
        nn.init.zeros_(self.readout.weight)

    def forward(self, x):
        a = x[..., 4:]
        centered = a - a.mean(1, keepdim=True)
        scale = centered.square().mean((1, 2), keepdim=True).clamp_min(1e-8).sqrt()
        best, second = a.topk(2, dim=1).values.split(1, dim=1)
        rival = torch.where(a == best, second, best)
        lead = (a - rival).amax(-1)
        quality = centered.mean(-1)
        features = torch.stack((lead, quality), -1) / scale
        return self.readout(self.expand(features)).squeeze(-1)
""",
        ),
    ),
    "discovery.dnn.specialist": (
        ReviewedBlock(
            card="dcn",
            name="signed_peak_and_background",
            description=(
                "Cross signed preferences with the corresponding item attributes. "
                "Learn separate weights for the strongest match and the average "
                "of the remaining matches, counting the peak only once."
            ),
            source="""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.expand = nn.Linear(2, 256, bias=False)
        self.readout = nn.Linear(256, 1, bias=False)
        nn.init.zeros_(self.readout.weight)

    def forward(self, x):
        q, a = x.chunk(2, -1)
        match = q * a
        peak = match.amax(-1)
        background = (match.sum(-1) - peak) / (match.size(-1) - 1)
        features = torch.stack((peak, background), -1)
        return self.readout(self.expand(features)).squeeze(-1)
""",
        ),
    ),
    "discovery.dnn.substitutes": (
        ReviewedBlock(
            card="dcn",
            name="shared_error_magnitude_cross",
            description=(
                "Cross each absolute mismatch with a bounded measure of its "
                "magnitude. A shared weight learns how the cost per unit changes "
                "for large errors while treating both signs equally."
            ),
            source="""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.cross = nn.Linear(1, 1, bias=False)
        nn.init.zeros_(self.cross.weight)
        self.expand = nn.Linear(1, 128, bias=False)
        self.readout = nn.Linear(128, 1, bias=False)
        nn.init.zeros_(self.readout.weight)

    def forward(self, x):
        q, a = x.chunk(2, -1)
        error = (q - a).abs()
        magnitude = error / (1 + error)
        adjustment = self.cross(magnitude.unsqueeze(-1)).squeeze(-1)
        cost = (error + error * adjustment).sum(-1, keepdim=True)
        return self.readout(self.expand(cost)).squeeze(-1)
""",
        ),
    ),
    "discovery.dnn.veto": (
        ReviewedBlock(
            card="deepsets",
            name="weakest_and_remaining_slack",
            description=(
                "Compute signed slack for each requirement. Pool the remaining "
                "slacks after removing one weakest value and learn separate "
                "weights for the weakest margin and the remaining average."
            ),
            source="""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.expand = nn.Linear(2, 256, bias=False)
        self.readout = nn.Linear(256, 1, bias=False)
        nn.init.zeros_(self.readout.weight)

    def forward(self, x):
        q, a = x.chunk(2, -1)
        slack = a - q
        weakest = slack.amin(-1)
        remaining = (slack.sum(-1) - weakest) / (slack.size(-1) - 1)
        features = torch.stack((weakest, remaining), -1)
        return self.readout(self.expand(features)).squeeze(-1)
""",
        ),
    ),
}
