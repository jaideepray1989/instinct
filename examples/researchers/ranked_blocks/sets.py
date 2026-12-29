"""Reviewed sets blocks from the ranked memory study. Keep source text stable."""

from ..reserve import ReviewedBlock

BLOCKS = {
    "discovery.sets.consensus": (
        ReviewedBlock(
            card="pool",
            name="trusted_residual_attention",
            description=(
                "Combine a confidence-weighted center and variance. Reweight individual "
                "readings using their squared deviations relative to this variance."
            ),
            source="""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.temperature = nn.Parameter(torch.zeros(1))
        self.penalty = nn.Parameter(torch.zeros(1))
        self.readout = nn.Linear(1, 1, bias=False)
        nn.init.constant_(self.readout.weight, 16.0)

    def forward(self, x):
        v, q = x[..., 2], x[..., 3]
        logits = (2.0 + 0.25 * self.temperature.tanh()) * q
        weights = logits.softmax(1)
        mean = (weights * v).sum(1, keepdim=True)
        squared = (v - mean).square()
        variance = (weights * squared).sum(1, keepdim=True)
        leverage = squared / (squared + variance).clamp_min(1e-8)
        adjusted = logits - 0.125 * self.penalty.tanh() * leverage
        estimate = (adjusted.softmax(1) * v).sum(1, keepdim=True)
        return self.readout(estimate / 16.0)
""",
        ),
    ),
    "discovery.sets.dispersion": (
        ReviewedBlock(
            card="pool",
            name="extreme_modulated_deviations",
            description=(
                "Pool centered RMS, mean absolute deviation and maximum absolute "
                "deviation. Use the largest deviation to control a bounded correction to "
                "RMS."
            ),
            source="""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.tail = nn.Parameter(torch.zeros(1))
        self.readout = nn.Linear(1, 1, bias=False)
        nn.init.constant_(self.readout.weight, 16.0)

    def forward(self, x):
        v = x[..., 2]
        deviations = (v - v.mean(1, keepdim=True)).abs()
        rms = torch.linalg.vector_norm(deviations, dim=1, keepdim=True) / v.size(1) ** 0.5
        typical = deviations.mean(1, keepdim=True)
        peak = deviations.amax(1, keepdim=True)
        contrast = (peak - rms) / (peak + rms).clamp_min(1e-8)
        estimate = rms + 0.125 * self.tail.tanh() * contrast * (rms - typical)
        return self.readout(estimate / 16.0)
""",
        ),
    ),
    "discovery.sets.gradient": (
        ReviewedBlock(
            card="pool",
            name="bounded_marginal_calibration",
            description=(
                "Pool the signed centered product and both marginal variances. A bounded "
                "gain lets either variance adjust the association without changing its "
                "sign."
            ),
            source="""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.adjust = nn.Parameter(torch.zeros(2))
        self.readout = nn.Linear(1, 1, bias=False)
        nn.init.constant_(self.readout.weight, 16.0)

    def forward(self, x):
        signals = torch.cat((x[..., :1], x[..., 2:3]), dim=-1)
        offsets = signals - signals.mean(1, keepdim=True)
        cross = (offsets[..., 0] * offsets[..., 1]).mean(1, keepdim=True)
        variance = offsets.square().mean(1)
        scale = (variance - 1.0) / (variance + 1.0)
        change = (scale * self.adjust).sum(1, keepdim=True).tanh()
        estimate = cross * (1.0 + 0.125 * change)
        return self.readout(estimate / 16.0)
""",
        ),
    ),
    "discovery.sets.locality": (
        ReviewedBlock(
            card="relations",
            name="neighbor_support_concentration",
            description=(
                "Score sensor pairs with one shared radial function. Pool support per "
                "sensor and measure how concentrated that support is before weighting its "
                "reading."
            ),
            source="""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.log_inverse_radius = nn.Parameter(torch.zeros(1))
        self.balance = nn.Parameter(torch.zeros(1))
        self.readout = nn.Linear(1, 1, bias=False)
        nn.init.constant_(self.readout.weight, 16.0)

    def forward(self, x):
        xy, v = x[..., :2], x[..., 2]
        distance = (xy[:, :, None] - xy[:, None]).square().sum(-1)
        edges = -distance * (2.0 * self.log_inverse_radius).exp()
        if v.size(1) > 1:
            diagonal = torch.eye(v.size(1), dtype=torch.bool, device=x.device)
            edges = edges.masked_fill(diagonal, -torch.inf)
        support = edges.logsumexp(2)
        concentration = edges.softmax(2).square().sum(2)
        scores = support + 0.125 * self.balance.tanh() * concentration
        estimate = (scores.softmax(1) * v).sum(1, keepdim=True)
        return self.readout(estimate / 16.0)
""",
        ),
    ),
    "discovery.sets.outlier-rejection": (
        ReviewedBlock(
            card="pool",
            name="median_with_clipped_asymmetry",
            description=(
                "Pool the central rank midpoint, median absolute deviation and mean of "
                "bounded deviations. Learn how much asymmetry to admit into the central "
                "estimate."
            ),
            source="""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.asymmetry = nn.Parameter(torch.zeros(1))
        self.readout = nn.Linear(1, 1, bias=False)
        nn.init.constant_(self.readout.weight, 16.0)

    def forward(self, x):
        v = x[..., 2]
        n = v.size(1)
        lo, hi = (n - 1) // 2, n // 2 + 1
        center = v.sort(1).values[:, lo:hi].mean(1, keepdim=True)
        offsets = v - center
        scale = offsets.abs().sort(1).values[:, lo:hi].mean(1, keepdim=True)
        direction = (offsets / scale.clamp_min(1e-8)).tanh().mean(1, keepdim=True)
        estimate = center + 0.125 * self.asymmetry.tanh() * scale * direction
        return self.readout(estimate / 16.0)
""",
        ),
    ),
    "discovery.sets.peak-load": (
        ReviewedBlock(
            card="pool",
            name="peak_prominence_calibration",
            description=(
                "Combine the hard peak, mean level and RMS dispersion. A bounded contrast "
                "between the upper excursion and RMS adjusts the peak in units of local "
                "spread."
            ),
            source="""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.prominence = nn.Parameter(torch.zeros(1))
        self.readout = nn.Linear(1, 1, bias=False)
        nn.init.constant_(self.readout.weight, 16.0)

    def forward(self, x):
        v = x[..., 2]
        center = v.mean(1, keepdim=True)
        peak = v.amax(1, keepdim=True)
        rms = torch.linalg.vector_norm(v - center, dim=1, keepdim=True) / v.size(1) ** 0.5
        excess = peak - center
        contrast = (excess - rms) / (excess + rms).clamp_min(1e-8)
        estimate = peak + 0.0625 * self.prominence.tanh() * rms * contrast
        return self.readout(estimate / 16.0)
""",
        ),
    ),
    "discovery.sets.range": (
        ReviewedBlock(
            card="pool",
            name="interior_weighted_span",
            description=(
                "Combine the two extrema and a pooled measure of how far the interior "
                "readings lie from both endpoints. Preserve symmetry under sign reversal."
            ),
            source="""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.interior = nn.Parameter(torch.zeros(1))
        self.readout = nn.Linear(1, 1, bias=False)
        nn.init.constant_(self.readout.weight, 16.0)

    def forward(self, x):
        v = x[..., 2]
        low, high = v.amin(1, keepdim=True), v.amax(1, keepdim=True)
        span = high - low
        unit = (v - low) / span.clamp_min(1e-8)
        occupancy = (unit * (1.0 - unit)).mean(1, keepdim=True)
        estimate = span * (1.0 + 0.0625 * self.interior.tanh() * occupancy)
        return self.readout(estimate / 16.0)
""",
        ),
    ),
}
