"""Set estimators with small, trainable corrections in measurement units.

The new heads start at zero so shrinking their weights preserves the anchor.
The pooling card motivates combining statistics. The anchors, contrasts and
update scales below are local hypotheses for the short training schedule.
"""

from ..ranked_blocks.sets import BLOCKS as RANKED_BLOCKS
from ..reserve import ReviewedBlock

BLOCKS = {
    "discovery.sets.consensus": (
        ReviewedBlock(
            card="pool",
            name="confidence_covariance_update",
            description=(
                "Start from confidence-weighted consensus. Pool the weighted covariance "
                "of readings and logits to estimate sensitivity to a temperature change. "
                "Damp the learned update when confidence varies widely."
            ),
            source="""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.readout = nn.Linear(1, 1, bias=False)
        nn.init.zeros_(self.readout.weight)

    def forward(self, x):
        values, confidence = x[..., 2], x[..., 3]
        weights = (2.0 * confidence).softmax(1)
        center = (weights * values).sum(1, keepdim=True)
        offsets = confidence - (weights * confidence).sum(1, keepdim=True)
        variance = (weights * offsets.square()).sum(1, keepdim=True)
        covariance = (weights * offsets * (values - center)).sum(1, keepdim=True)
        return center + 0.125 * self.readout(covariance / (1.0 + variance))
""",
        ),
    ),
    "discovery.sets.dispersion": (
        ReviewedBlock(
            card="pool",
            name="absolute_rms_contrast",
            description=(
                "Compare centered RMS with mean absolute deviation on a Gaussian "
                "scale. Let their relative disagreement adjust RMS by a bounded "
                "fraction while preserving zero spread for constant readings."
            ),
            source="""import math
import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.readout = nn.Linear(1, 1, bias=False)
        nn.init.zeros_(self.readout.weight)

    def forward(self, x):
        values = x[..., 2]
        offsets = values - values.mean(1, keepdim=True)
        length = torch.linalg.vector_norm(offsets, dim=1, keepdim=True)
        rms = length / math.sqrt(values.size(1))
        typical = math.sqrt(math.pi / 2.0) * offsets.abs().mean(1, keepdim=True)
        contrast = (typical - rms) / (typical + rms).clamp_min(1e-8)
        return rms + 0.125 * rms * self.readout(contrast).tanh()
""",
        ),
    ),
    "discovery.sets.gradient": (
        ReviewedBlock(
            card="pool",
            name="signed_product_agreement",
            description=(
                "Pool signed and absolute horizontal cross products after centering. "
                "Allow a small change in association strength when positive and "
                "negative contributions cancel, preserving the sign and units."
            ),
            source="""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.readout = nn.Linear(1, 1, bias=False)
        nn.init.zeros_(self.readout.weight)

    def forward(self, x):
        horizontal, values = x[..., 0], x[..., 2]
        dx = horizontal - horizontal.mean(1, keepdim=True)
        dv = values - values.mean(1, keepdim=True)
        products = dx * dv
        association = products.mean(1, keepdim=True)
        magnitude = products.abs().mean(1, keepdim=True)
        cancellation = (magnitude - association.abs()) / magnitude.clamp_min(1e-8)
        return association + 0.125 * association * self.readout(cancellation).tanh()
""",
        ),
    ),
    "discovery.sets.locality": RANKED_BLOCKS["discovery.sets.locality"],
    "discovery.sets.outlier-rejection": (
        ReviewedBlock(
            card="pool",
            name="trimmed_mean_median_contrast",
            description=(
                "Anchor at the midpoint of the central ranks. Compare it with the "
                "mean after trimming each outer quarter and bound the shift using "
                "only deviations inside the retained band."
            ),
            source="""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.readout = nn.Linear(1, 1, bias=False)
        nn.init.zeros_(self.readout.weight)

    def forward(self, x):
        ordered = x[..., 2].sort(1).values
        n = ordered.size(1)
        center = ordered[:, (n - 1) // 2 : n // 2 + 1].mean(1, keepdim=True)
        trim = (n + 1) // 4
        offsets = ordered[:, trim : n - trim] - center
        spread = offsets.abs().mean(1, keepdim=True)
        skew = offsets.mean(1, keepdim=True) / spread.clamp_min(1e-8)
        return center + 0.125 * spread * self.readout(skew).tanh()
""",
        ),
    ),
    "discovery.sets.peak-load": (
        ReviewedBlock(
            card="pool",
            name="runner_up_margin",
            description=(
                "Combine the maximum, its separation from the runner-up and the "
                "array's RMS spread. Learn a bounded correction for isolated peaks "
                "that vanishes when the two largest readings agree."
            ),
            source="""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.readout = nn.Linear(1, 1, bias=False)
        nn.init.zeros_(self.readout.weight)

    def forward(self, x):
        values = x[..., 2]
        leaders = values.topk(min(2, values.size(1)), dim=1).values
        peak = leaders[:, :1]
        margin = peak - leaders[:, -1:]
        offsets = values - values.mean(1, keepdim=True)
        length = torch.linalg.vector_norm(offsets, dim=1, keepdim=True)
        rms = length / values.size(1) ** 0.5
        isolation = margin / (margin + rms).clamp_min(1e-8)
        return peak + 0.0625 * rms * self.readout(isolation).tanh()
""",
        ),
    ),
    "discovery.sets.range": RANKED_BLOCKS["discovery.sets.range"],
}
