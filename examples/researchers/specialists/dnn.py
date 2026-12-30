"""Generate small, permutation-equivariant scoring modules from a closed menu."""

from textwrap import indent

# Each entry gives the public description, feature width and a fixed forward body.
_BLOCKS = {
    "dcn": {
        "aligned": (
            "Aligned query-item products with shared and coordinate-specific weights",
            5,
            """p = q * v
z = torch.cat((p, p.sum(-1, keepdim=True)), -1)""",
        ),
        "outer": (
            "Full matrix of query-item products plus item main effects",
            20,
            """p = q.unsqueeze(-1) * v.unsqueeze(-2)
z = torch.cat((v, p.flatten(-2)), -1)""",
        ),
        "product_order": (
            "Ordered aligned products plus smooth upper and lower extremes",
            6,
            """p = q * v
upper = (p * (3 * p).softmax(-1)).sum(-1, keepdim=True)
lower = (p * (-3 * p).softmax(-1)).sum(-1, keepdim=True)
z = torch.cat((p.sort(-1).values, upper, lower), -1)""",
        ),
        "distance": (
            "Symmetric absolute and quadratic query-item discrepancies",
            3,
            """a = (v - q).abs()
z = torch.stack((a.mean(-1), a.square().mean(-1), a.amax(-1)), -1)""",
        ),
        "gap_order": (
            "Order statistics of item minus query, split into two-sided hinges",
            8,
            """r = (v - q).sort(-1).values
z = torch.cat((r.relu(), (-r).relu()), -1)""",
        ),
    },
    "deepsets": {
        "center": (
            "Absolute, quadratic and maximum deviations from the slate centroid",
            3,
            """a = (v - v.mean(1, keepdim=True)).abs()
z = torch.stack((a.mean(-1), a.square().mean(-1), a.amax(-1)), -1)""",
        ),
        "neighbors": (
            "Nearest-neighbor radii and local mean distances in item space",
            4,
            """d = torch.cdist(v, v).sort(-1).values[..., 1:]
r = d[..., 0]
z = torch.stack((r, r.square(), d[..., 1], d[..., :3].mean(-1)), -1)""",
        ),
        "density": (
            "Multiscale Gaussian crowding and mean distance to peers",
            4,
            """d = torch.cdist(v, v)
s = d.square()
z = torch.stack(((-4 * s).exp().sum(-1), (-s).exp().sum(-1),
                 (-s / 4).exp().sum(-1), d.mean(-1)), -1)""",
        ),
        "competition": (
            "Item attributes and positive leads over the best peer, by axis and pooled",
            10,
            """top = v.topk(2, dim=1).values
peer = torch.where(v == top[:, :1], top[:, 1:], top[:, :1])
lead = (v - peer).relu()
z = torch.cat((v, lead, v.mean(-1, keepdim=True), lead.amax(-1, keepdim=True)), -1)""",
        ),
        "context": (
            "Local and query-crossed attributes with mean and max slate context",
            16,
            """z = torch.cat((v, q * v, v - v.mean(1, keepdim=True),
               v - v.amax(1, keepdim=True)), -1)""",
        ),
    },
}

MENU = {
    card: {name: spec[0] for name, spec in blocks.items()}
    for card, blocks in _BLOCKS.items()
}

# Keep a direct path to the readout even when a learned nonlinear branch is used.
_HEADS = {
    "linear": (0, "", ""),
    "nonlinear": (
        32,
        "self.hidden = nn.Sequential(nn.Linear({width}, 32), nn.SiLU())\n",
        "z = torch.cat((z, self.hidden(z)), -1)\n",
    ),
}


def source(card, block, head):
    """Return a standalone module. All generated code comes from fixed fragments."""
    _, width, body = _BLOCKS[card][block]
    extra, setup, transform = _HEADS[head]
    init = setup.format(width=width) + f"self.readout = nn.Linear({width + extra}, 1)"
    forward = body + "\n" + transform + "return 4.0 * self.readout(z).squeeze(-1)"
    return f"""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
{indent(init, "        ")}
        nn.init.normal_(self.readout.weight, std=0.01)
        nn.init.zeros_(self.readout.bias)

    def forward(self, x):
        q, v = x.split(4, dim=-1)
{indent(forward, "        ")}
"""
