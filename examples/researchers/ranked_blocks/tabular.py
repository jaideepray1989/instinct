"""Reviewed tabular blocks from the ranked memory study. Keep source text stable."""

from ..reserve import ReviewedBlock

BLOCKS = {
    "discovery.tabular.load-zone": (
        ReviewedBlock(
            card="film",
            name="signed_contrast_film",
            description=(
                "A signed control drives an affine map on the contrast of two pooled "
                "levels. A separate common level bypasses the modulation, so the head "
                "learns both the overall response and the direction of routing."
            ),
            source="""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.affine = nn.Linear(1, 2, bias=False)
        nn.init.zeros_(self.affine.weight)
        self.readout = nn.Linear(2, 1, bias=False)
        nn.init.zeros_(self.readout.weight)

    def forward(self, x):
        levels = x[:, 4:12].reshape(-1, 2, 4).sum(-1) / 2
        left, right = levels.split(1, dim=1)
        common = (left + right) / (2 ** 0.5)
        contrast = (left - right) / (2 ** 0.5)
        control = x[:, :1].sign()
        scale, shift = self.affine(control).chunk(2, dim=1)
        switched = (control + scale) * contrast + shift
        return self.readout(8 * torch.cat((common, switched), dim=1))
""",
        ),
    ),
    "discovery.tabular.normalized-load": (
        ReviewedBlock(
            card="film",
            name="rms_capacity_film",
            description=(
                "Capacity RMS sets a positive inverse gain on utilization RMS. A learned "
                "floor keeps the gain finite, and normalizing the gain at unit capacity "
                "separates attenuation from overall calibration."
            ),
            source="""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.log_floor = nn.Parameter(torch.zeros(1))
        self.readout = nn.Linear(1, 1, bias=False)
        nn.init.zeros_(self.readout.weight)

    def forward(self, x):
        panels = x[:, :8].reshape(-1, 2, 4)
        rms = (panels.square().mean(-1) + 1e-8).sqrt()
        demand, capacity = rms.split(1, dim=1)
        floor = 0.5 * self.log_floor.exp()
        scale = (1 + floor) / (capacity + floor)
        return self.readout(8 * scale * demand)
""",
        ),
    ),
    "discovery.tabular.panel-match": (
        ReviewedBlock(
            card="film",
            name="antisymmetric_pair_film",
            description=(
                "At each matched location a shared bounded network uses the magnitude of "
                "one reading to adjust its signed gain on the other. Average both "
                "directions, pool across locations and contrast the adjacent pairs."
            ),
            source="""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.condition = nn.Linear(1, 1)
        nn.init.zeros_(self.condition.weight)
        nn.init.zeros_(self.condition.bias)
        self.readout = nn.Linear(1, 1, bias=False)
        nn.init.ones_(self.readout.weight)

    def gain(self, context):
        magnitude = context.abs().unsqueeze(-1) - 1
        correction = self.condition(magnitude).squeeze(-1).tanh()
        return context * (1 + 0.5 * correction)

    def forward(self, x):
        left, right = x.reshape(-1, 2, 2, 4).unbind(2)
        aligned = (self.gain(left) * right + self.gain(right) * left) / 2
        pooled = aligned.sum(-1)
        contrast = pooled[:, :1] - pooled[:, 1:]
        return self.readout(contrast / (8 ** 0.5))
""",
        ),
    ),
    "discovery.tabular.phase-lock": (
        ReviewedBlock(
            card="fourier",
            name="shared_quadrature",
            description=(
                "Map each first-panel coordinate to a sine and cosine pair with one "
                "learned positive frequency. Pool both components across locations and "
                "learn the amplitude and phase through a linear head."
            ),
            source="""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.log_rate = nn.Parameter(torch.zeros(1))
        self.readout = nn.Linear(2, 1, bias=False)
        nn.init.zeros_(self.readout.weight)

    def forward(self, x):
        phase = x[:, :4] * (torch.pi * self.log_rate.exp())
        waves = torch.stack((phase.cos(), phase.sin()), dim=-1)
        return self.readout(8 * waves.mean(dim=1))
""",
        ),
    ),
    "discovery.tabular.relative-order": (
        ReviewedBlock(
            card="film",
            name="confidence_scaled_comparison",
            description=(
                "A shared FiLM gain uses the absolute matched gap to calibrate the signed "
                "comparison at each sensor. A bounded scale and zero shift preserve sign "
                "reversal, and the linear head estimates the offset and contrast "
                "separately."
            ),
            source="""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.log_slope = nn.Parameter(torch.tensor(8.0))
        self.condition = nn.Linear(1, 1, bias=False)
        nn.init.zeros_(self.condition.weight)
        self.readout = nn.Linear(2, 1, bias=False)
        nn.init.zeros_(self.readout.weight)

    def forward(self, x):
        gap = x[:, :4] - x[:, 4:8]
        confidence = gap.abs().tanh().unsqueeze(-1)
        gain = 1 + 0.25 * self.condition(confidence).squeeze(-1).tanh()
        response = torch.tanh(self.log_slope.exp() * gap)
        contrast = (gain * response).mean(1, keepdim=True)
        features = torch.cat((torch.ones_like(contrast), contrast), dim=1)
        return self.readout(4 * features)
""",
        ),
        ReviewedBlock(
            card="fourier",
            name="compressed_gap_harmonics",
            description=(
                "Compress matched differences to a bounded angle with a learned scale. "
                "The first sine harmonic supplies a monotone odd comparison and the "
                "second adjusts its shape near ties. Pool across sensors and learn a "
                "constant term separately."
            ),
            source="""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.log_scale = nn.Parameter(torch.tensor(8.0))
        self.register_buffer("harmonics", torch.arange(1.0, 3.0))
        self.readout = nn.Linear(3, 1, bias=False)
        nn.init.zeros_(self.readout.weight)

    def forward(self, x):
        gap = x[:, :4] - x[:, 4:8]
        angle = torch.atan(self.log_scale.exp() * gap)
        waves = (angle.unsqueeze(-1) * self.harmonics).sin().mean(1)
        features = torch.cat((torch.ones_like(waves[:, :1]), waves), dim=1)
        return self.readout(4 * features)
""",
        ),
    ),
    "discovery.tabular.risk-band": (
        ReviewedBlock(
            card="fourier",
            name="fourier_arc_occupancy",
            description=(
                "Embed each reading on the unit circle using a long-period Fourier pair. "
                "A learned direction and angular cutoff select one arc. A trainable soft "
                "threshold converts its projection to occupancy before per-panel "
                "averaging."
            ),
            source="""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.direction = nn.Parameter(torch.zeros(1))
        self.aperture = nn.Parameter(torch.zeros(1))
        self.sharpness = nn.Parameter(torch.zeros(1))
        self.readout = nn.Linear(1, 1, bias=False)
        nn.init.ones_(self.readout.weight)

    def forward(self, x):
        rate = torch.pi / 6
        angle = rate * x.clamp(-5, 5)
        center = rate * (1 + 0.2 * self.direction.tanh())
        radius = rate * (0.48 + 0.2 * self.aperture.tanh())
        projection = angle.cos() * center.cos() + angle.sin() * center.sin()
        margin = (projection - radius.cos()) / (rate * radius.sin())
        occupied = torch.sigmoid(margin * (self.sharpness + 6).exp())
        counts = occupied.reshape(-1, 4, 4).sum(-1).mean(-1, keepdim=True)
        return self.readout(counts)
""",
        ),
    ),
    "discovery.tabular.shared-response": (
        ReviewedBlock(
            card="film",
            name="antisymmetric_sensor_film",
            description=(
                "At each sensor a shared linear conditioner maps panel two to a gain for "
                "panel one. A second map converts the signed difference of the final two "
                "readings to a shift. Apply the affine modulation before tanh and pool "
                "the four bounded responses."
            ),
            source="""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Linear(1, 1, bias=False)
        self.shift = nn.Linear(1, 1, bias=False)
        nn.init.ones_(self.scale.weight)
        nn.init.ones_(self.shift.weight)
        self.readout = nn.Linear(1, 1, bias=False)
        nn.init.zeros_(self.readout.weight)

    def forward(self, x):
        values, context, first, second = x.reshape(-1, 4, 4).unbind(1)
        gain = self.scale(context.unsqueeze(-1)).squeeze(-1)
        offset = self.shift((first - second).unsqueeze(-1)).squeeze(-1)
        responses = torch.tanh(gain * values + offset)
        pooled = responses.sum(1, keepdim=True) / 2
        return self.readout(8 * pooled)
""",
        ),
    ),
}
