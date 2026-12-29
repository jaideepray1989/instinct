"""Generate small regression modules for four panels of four measurements."""

from textwrap import indent

# Each block specifies a menu entry, output width, constructor and forward body.
_BLOCKS = {
    "film": {
        "routing": (
            "Smooth to sharp gates from the first panel mean modulate downstream means",
            15,
            """self.slopes = nn.Parameter(torch.tensor([1., 4., 16., 64.]))
self.offsets = nn.Parameter(torch.zeros(4))
self.shift = nn.Parameter(torch.zeros(4, 3))""",
            """means = x.reshape(-1, 4, 4).mean(-1)
gates = torch.tanh(means[:, :1] * self.slopes + self.offsets)
values = 2.0 * means[:, 1:]
routed = gates.unsqueeze(-1) * (values.unsqueeze(1) + self.shift)
z = torch.cat((values, routed.flatten(1)), -1)""",
        ),
        "capacity": (
            "Scale first-panel features by signed, magnitude, energy and inverse capacity gates",
            27,
            """self.gain = nn.Parameter(torch.ones(9, 3))
self.shift = nn.Parameter(torch.zeros(9, 3))""",
            """a, b = x[:, :4], x[:, 4:8]
values = torch.stack((2 * a.mean(-1), a.abs().mean(-1),
                      2 * a.tanh().mean(-1)), -1)
level = 2 * b.mean(-1)
energy = b.square().mean(-1)
gates = torch.stack((torch.ones_like(level), level, level.abs(), level.tanh(),
                     b.abs().mean(-1), b.amax(-1), energy,
                     (1 + energy).reciprocal(), (0.25 + energy).rsqrt()), -1)
scale = gates.unsqueeze(-1) * self.gain
shift = gates.unsqueeze(-1) * self.shift
z = (values.unsqueeze(1) * scale + shift).flatten(1)""",
        ),
        "alignment": (
            "Means of matched products and products of means for all six panel pairs",
            12,
            """self.register_buffer("pairs", torch.triu_indices(4, 4, offset=1))
self.gain = nn.Parameter(torch.ones(6, 1))
self.shift = nn.Parameter(torch.zeros(6, 1))""",
            """panels = x.reshape(-1, 4, 4)
a = panels[:, self.pairs[0]]
b = panels[:, self.pairs[1]]
matched = a * (self.gain * b) + self.shift * b
global_pair = (self.gain * a.mean(-1, keepdim=True) + self.shift) * b.mean(-1, keepdim=True)
z = torch.cat((2 * matched.mean(-1), 4 * global_pair.squeeze(-1)), -1)""",
        ),
        "contrast": (
            "Pool shared multiscale tanh responses to matched differences on panels one and two",
            4,
            """self.slopes = nn.Parameter(torch.tensor([1., 4., 16., 64.]))
self.offsets = nn.Parameter(torch.zeros(4))""",
            """value = x[:, :4].unsqueeze(-1)
shift = self.offsets - self.slopes * x[:, 4:8].unsqueeze(-1)
z = torch.tanh(self.slopes * value + shift).mean(1)""",
        ),
        "elements": (
            "A shared modulated MLP combines four channels at each sensor before averaging",
            48,
            """self.value = nn.Linear(4, 48)
self.condition = nn.Linear(4, 96)
self.mix = nn.Sequential(nn.Linear(48, 48), nn.SiLU())""",
            """sensors = x.reshape(-1, 4, 4).transpose(1, 2)
scale, shift = self.condition(sensors).chunk(2, dim=-1)
h = nn.functional.silu(self.value(sensors) * (1 + scale) + shift)
z = (h + self.mix(h)).mean(1)""",
        ),
    },
    "fourier": {
        "cycles": (
            "Average sine and cosine features with learned frequencies shared by first-panel sensors",
            64,
            """self.frequency = nn.Parameter(torch.arange(1., 33.))""",
            """angle = x[:, :4].unsqueeze(-1) * self.frequency
z = 2 * torch.cat((angle.sin().mean(1), angle.cos().mean(1)), -1)""",
        ),
        "aggregate": (
            "Learn separate Fourier banks for the first panel total and individual readings",
            96,
            """self.sensor_frequency = nn.Parameter(torch.arange(1., 25.))
self.total_frequency = nn.Parameter(0.5 * torch.arange(1., 25.))""",
            """panel = x[:, :4]
angle = panel.unsqueeze(-1) * self.sensor_frequency
total = panel.sum(-1, keepdim=True) * self.total_frequency
z = torch.cat((total.sin(), total.cos(), 2 * angle.sin().mean(1),
               2 * angle.cos().mean(1)), -1)""",
        ),
        "bands": (
            "Pool 128 Fourier harmonics over all readings with tapered high frequencies for occupancy",
            256,
            """harmonics = torch.arange(1., 129.)
self.frequency = nn.Parameter(harmonics * (torch.pi / 4))
self.register_buffer("taper", (1 + (harmonics / 10).square()).rsqrt())""",
            """angle = x.unsqueeze(-1) * self.frequency
s = angle.sin().mean(1) * self.taper
c = angle.cos().mean(1) * self.taper
z = 2 * torch.cat((s, c), -1)""",
        ),
    },
}

MENU = {
    card: {name: spec[0] for name, spec in blocks.items()}
    for card, blocks in _BLOCKS.items()
}

# A residual nonlinear branch leaves the direct linear path available to both heads.
_HEADS = {
    "linear": (0, "", ""),
    "nonlinear": (
        32,
        "self.hidden = nn.Sequential(nn.Linear({width}, 32), nn.SiLU())\n",
        "z = torch.cat((z, self.hidden(z)), -1)\n",
    ),
}


def source(card, block, head):
    """Select only fixed fragments and return a standalone torch regression module."""
    _, width, setup, body = _BLOCKS[card][block]
    extra, init_head, apply_head = _HEADS[head]
    init = setup + "\n" + init_head.format(width=width)
    init += f"self.readout = nn.Linear({width + extra}, 1)"
    forward = body + "\n" + apply_head + "return 4.0 * self.readout(z)"
    return f"""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
{indent(init, "        ")}
        nn.init.normal_(self.readout.weight, std=0.01)
        nn.init.zeros_(self.readout.bias)

    def forward(self, x):
{indent(forward, "        ")}
"""
