"""Reviewed dnn blocks from the ranked memory study. Keep source text stable."""

from ..reserve import ReviewedBlock

BLOCKS = {
    "discovery.dnn.catalog-center": (
        ReviewedBlock(
            card="deepsets",
            name="adaptive_consensus_center",
            description=(
                "Pool the item coordinates, then pool residual vectors with radial "
                "weights. A learned scalar moves the reference point toward or away from "
                "that weighted center before a shared squared-distance head."
            ),
            source="""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.shift = nn.Parameter(torch.zeros(()))
        self.expand = nn.Linear(1, 64, bias=False)
        self.readout = nn.Linear(64, 1)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, x):
        a = x[..., 4:]
        d = a - a.mean(1, keepdim=True)
        w = (1 + d.square().mean(-1, keepdim=True)).reciprocal()
        offset = (w * d).sum(1, keepdim=True) / w.sum(1, keepdim=True).clamp_min(1e-6)
        moved = d - self.shift.tanh() * offset
        z = moved.square().sum(-1, keepdim=True)
        z = z - z.mean(1, keepdim=True)
        h = self.expand(z.unsqueeze(-1)).flatten(-2)
        return self.readout(h).squeeze(-1)
""",
        ),
    ),
    "discovery.dnn.compatibility": (
        ReviewedBlock(
            card="dcn",
            name="relative_preference_cross",
            description=(
                "Cross each signed query-item product with the corresponding fraction of "
                "query energy. A shared trainable coefficient adjusts the influence of "
                "dominant preferences."
            ),
            source="""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.cross = nn.Linear(1, 1, bias=False)
        nn.init.zeros_(self.cross.weight)
        self.expand = nn.Linear(1, 64, bias=False)
        self.readout = nn.Linear(64, 1)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, x):
        q, a = x.chunk(2, -1)
        power = q.square()
        share = power / power.sum(-1, keepdim=True).clamp_min(1e-6)
        contrast = share - share.mean(-1, keepdim=True)
        gain = self.cross(contrast.unsqueeze(-1)).squeeze(-1)
        z = ((q * a) * (1 + gain)).sum(-1, keepdim=True)
        z = z - z.mean(1, keepdim=True)
        h = self.expand(z.unsqueeze(-1)).flatten(-2)
        return self.readout(h).squeeze(-1)
""",
        ),
    ),
    "discovery.dnn.distinctiveness": (
        ReviewedBlock(
            card="deepsets",
            name="pooled_spread_metric",
            description=(
                "Pool the item mean and then the four centered second moments. A shared, "
                "bounded map converts relative dispersion into coordinate weights for the "
                "squared deviations."
            ),
            source="""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(()))
        self.expand = nn.Linear(1, 64, bias=False)
        self.readout = nn.Linear(64, 1)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, x):
        a = x[..., 4:]
        sq = (a - a.mean(1, keepdim=True)).square()
        spread = sq.mean(1, keepdim=True)
        overall = spread.mean(-1, keepdim=True)
        contrast = (spread - overall) / (spread + overall).clamp_min(1e-6)
        weight = 1 + self.scale.tanh() * contrast
        z = (sq * weight).sum(-1, keepdim=True)
        z = z - z.mean(1, keepdim=True)
        h = self.expand(z.unsqueeze(-1)).flatten(-2)
        return self.readout(h).squeeze(-1)
""",
        ),
    ),
    "discovery.dnn.scarcity": (
        ReviewedBlock(
            card="deepsets",
            name="competitor_mass_margin",
            description=(
                "Sum exponential item embeddings by attribute and remove the focal item. "
                "Express competitor mass relative to the best rival, learn its effect on "
                "each gap and score the strongest adjusted gap alongside mean quality."
            ),
            source="""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.crowding = nn.Linear(1, 1, bias=False)
        nn.init.zeros_(self.crowding.weight)
        self.expand = nn.Linear(1, 64, bias=False)
        self.readout = nn.Linear(128, 1)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, x):
        a = x[..., 4:]
        best, second = a.topk(2, dim=1).values.split(1, dim=1)
        rival = torch.where(a == best, second, best)
        mass = (a - best).exp()
        others = (mass.sum(1, keepdim=True) - mass).clamp_min(1e-6)
        log_count = others.log() - (rival - best)
        adjusted = (a - rival) + self.crowding(log_count.unsqueeze(-1)).squeeze(-1)
        z = torch.stack((adjusted.amax(-1), a.mean(-1)), -1)
        z = z - z.mean(1, keepdim=True)
        h = self.expand(z.unsqueeze(-1)).flatten(-2)
        return self.readout(h).squeeze(-1)
""",
        ),
    ),
    "discovery.dnn.specialist": (
        ReviewedBlock(
            card="dcn",
            name="gap_conditioned_support",
            description=(
                "Cross mean nonpeak signed agreement with inverse peak separation. A "
                "zero-initialized two-coefficient map learns both a background support "
                "effect and a separate effect for close contests."
            ),
            source="""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.cross = nn.Linear(2, 1, bias=False)
        nn.init.zeros_(self.cross.weight)
        self.expand = nn.Linear(1, 64, bias=False)
        self.readout = nn.Linear(64, 1)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, x):
        q, a = x.chunk(2, -1)
        ordered = (q * a).sort(-1, descending=True).values
        peak = ordered[..., :1]
        gap = peak - ordered[..., 1:2]
        rest = ordered[..., 1:].mean(-1, keepdim=True)
        support = torch.cat((rest, rest / (1 + gap)), -1)
        z = peak + self.cross(support)
        z = z - z.mean(1, keepdim=True)
        h = self.expand(z.unsqueeze(-1)).flatten(-2)
        return self.readout(h).squeeze(-1)
""",
        ),
    ),
    "discovery.dnn.substitutes": (
        ReviewedBlock(
            card="dcn",
            name="symmetric_error_cross",
            description=(
                "Multiply each absolute error by the sum of errors on the other "
                "coordinates. Normalize the pooled cross by one plus the total error, and "
                "learn its contribution to an additive distance."
            ),
            source="""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.cross = nn.Linear(1, 1, bias=False)
        nn.init.zeros_(self.cross.weight)
        self.expand = nn.Linear(1, 64, bias=False)
        self.readout = nn.Linear(64, 1)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, x):
        q, a = x.chunk(2, -1)
        error = (q - a).abs()
        total = error.sum(-1, keepdim=True)
        other = (total - error) / (1 + total)
        z = (error * (1 + self.cross(other.unsqueeze(-1)).squeeze(-1))).sum(-1, keepdim=True)
        z = z - z.mean(1, keepdim=True)
        h = self.expand(z.unsqueeze(-1)).flatten(-2)
        return self.readout(h).squeeze(-1)
""",
        ),
    ),
    "discovery.dnn.veto": (
        ReviewedBlock(
            card="deepsets",
            name="weakest_margin_pool",
            description=(
                "Encode each requirement by its distance above the weakest signed margin "
                "and by its own deficit. Average these shared features to learn a "
                "correction to the explicit minimum."
            ),
            source="""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool = nn.Linear(2, 1, bias=False)
        nn.init.zeros_(self.pool.weight)
        self.expand = nn.Linear(1, 64, bias=False)
        self.readout = nn.Linear(64, 1)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, x):
        q, a = x.chunk(2, -1)
        slack = a - q
        floor = slack.amin(-1, keepdim=True)
        near = (floor - slack).exp()
        deficit = (-slack).relu()
        context = torch.stack((near, deficit), -1).mean(-2)
        z = floor + self.pool(context)
        z = z - z.mean(1, keepdim=True)
        h = self.expand(z.unsqueeze(-1)).flatten(-2)
        return self.readout(h).squeeze(-1)
""",
        ),
    ),
}
