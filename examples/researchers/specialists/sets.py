"""Small permutation-invariant regressors assembled from trusted fragments."""

from textwrap import dedent, indent

# Each entry is (description, width, extra layers, pooling expression).
# A bank has interchangeable channels. Retain the mean response but enlarge
# within-bank contrasts so a short optimization can distinguish nearby pools.
_CONTRAST = """
h = h + 2.0 * (h - h.mean(dim=1, keepdim=True))
"""
_TAILS = """
v = z.unsqueeze(2)
beta = z.new_tensor([0.5, 1., 2., 4., 8., 16., 32.])
hi = torch.cat(((v * (v * beta).softmax(dim=1)).sum(dim=1),
                z.amax(dim=1, keepdim=True)), dim=1)
"""
_DISTANCE = """
p = x[:, :, :2]
d2 = (p.unsqueeze(2) - p.unsqueeze(1)).square().sum(dim=-1)
"""
_WEIGHTED = """
h = (z.unsqueeze(2) * scores.softmax(dim=1)).sum(dim=1)
"""
_POOL = {
    "confidence": (
        "Pool measurements with tempered logit, sigmoid and softplus weights.",
        10,
        "",
        """
a = x[:, :, 3:4]
t = a * z.new_tensor([0.5, 1., 2.])
scores = torch.cat((a * z.new_tensor([0., 0.5, 1., 2.]),
                    torch.nn.functional.logsigmoid(t),
                    torch.nn.functional.softplus(t).clamp_min(1e-12).log()), dim=2)
"""
        + _WEIGHTED
        + _CONTRAST,
    ),
    "temperature": (
        "Confidence softmax pools from uniform to sharply selective.",
        8,
        "",
        """
scores = x[:, :, 3:4] * z.new_tensor([0., 0.25, 0.5, 0.75, 1., 1.25, 1.5, 2.])
"""
        + _WEIGHTED
        + _CONTRAST,
    ),
    "ranks": (
        "Symmetric central order-statistic pools from median to full mean.",
        8,
        "",
        """
radius = (2 * torch.arange(n, device=x.device) + 1 - n).abs()
width = z.new_tensor([0., 0.22, 0.35, 0.45, 0.6, 0.72, 0.85, 1.])
w = (radius.unsqueeze(1) <= (width * n).clamp_min(1)).to(z.dtype)
h = z.sort(dim=1).values @ (w / w.sum(dim=0))
"""
        + _CONTRAST,
    ),
    "spread": (
        "Centered absolute, quadratic and root-mean-square moments with finite-size adjustments.",
        8,
        "",
        """
d = (z - z.mean(dim=1, keepdim=True)).abs()
v = d.square().mean(dim=1, keepdim=True)
s = (v + 1e-8).sqrt()
c = n / max(n - 1, 1)
h = torch.cat((v, c*v, s, c**0.5*s, d.mean(dim=1, keepdim=True),
               d.pow(1.5).mean(dim=1, keepdim=True), v.log1p(), (0.25 + v).sqrt() - 0.5), dim=1)
"""
        + _CONTRAST,
    ),
    "association": (
        "Centered horizontal cross-moments, standardized associations and regularized slopes.",
        8,
        "",
        """
u = x[:, :, 0]
a = u - u.mean(dim=1, keepdim=True)
b = z - z.mean(dim=1, keepdim=True)
cov = (a * b).mean(dim=1, keepdim=True)
sx = (a.square().mean(dim=1, keepdim=True) + 1e-6).sqrt()
sz = (b.square().mean(dim=1, keepdim=True) + 1e-6).sqrt()
h = torch.cat((cov, cov * (n / max(n-1, 1)), cov / sx, cov / sz,
               cov / (sx * sz), cov / (sx.square() + 0.1),
               cov / (sz.square() + 0.1), cov / (sx * sz + 0.1)), dim=1)
"""
        + _CONTRAST,
    ),
    "peak": (
        "Upper envelope from smooth attention to hard max pooling.",
        8,
        "",
        _TAILS
        + """
h = hi
"""
        + _CONTRAST,
    ),
    "bounds": (
        "Separate multiscale high and low measurement envelopes.",
        16,
        "",
        _TAILS
        + """
lo = torch.cat(((v * (-v * beta).softmax(dim=1)).sum(dim=1),
                z.amin(dim=1, keepdim=True)), dim=1)
h = torch.cat((hi, lo), dim=1)
""",
    ),
    "deepsets": (
        "Pointwise network on raw and centered rows with mean and extremum pooling.",
        72,
        """
self.embed = nn.Sequential(nn.Linear(12, 32), nn.SiLU(), nn.Linear(32, 24))
""",
        """
d = x - x.mean(dim=1, keepdim=True)
e = self.embed(torch.cat((x, d, d * d[:, :, 2:3]), dim=2))
h = torch.cat((e.mean(dim=1), e.amax(dim=1), e.amin(dim=1)), dim=1)
""",
    ),
}

_RELATIONS = {
    "density": (
        "Pool signals by Gaussian neighborhood mass over a range of spatial scales.",
        8,
        "",
        _DISTANCE
        + """
beta = z.new_tensor([0., 0.25, 0.5, 1., 2., 4., 8., 16.])
eye = torch.eye(n, device=x.device, dtype=torch.bool)
affinity = -d2.unsqueeze(3) * beta
scores = torch.logsumexp(affinity.masked_fill(eye.unsqueeze(2), -1e8), dim=2)
"""
        + _WEIGHTED
        + _CONTRAST,
    ),
    "neighbors": (
        "Pool by nearest and local mean squared distance with multiple attention temperatures.",
        8,
        "",
        _DISTANCE
        + """
ordered = d2.sort(dim=2).values
r = torch.stack((ordered[:, :, :2].mean(dim=2), ordered[:, :, :4].mean(dim=2)), dim=2)
scores = (-r.unsqueeze(3) * z.new_tensor([0.25, 1., 4., 16.])).flatten(2)
"""
        + _WEIGHTED
        + _CONTRAST,
    ),
    "soft_rank": (
        "Smooth pairwise comparisons and central rank windows for robust location.",
        9,
        "",
        """
diff = z.unsqueeze(2) - z.unsqueeze(1)
ranks = (diff.unsqueeze(3) * z.new_tensor([1., 5., 25.])).tanh().mean(dim=2)
scores = (-ranks.square().unsqueeze(3) * z.new_tensor([1., 5., 25.])).flatten(2)
"""
        + _WEIGHTED
        + _CONTRAST,
    ),
    "differences": (
        "Absolute and quadratic pairwise gaps with soft clipping.",
        8,
        "",
        """
gap = (z.unsqueeze(2) - z.unsqueeze(1)).abs().unsqueeze(3)
t = z.new_tensor([0.25, 0.5, 1.])
h = torch.cat((gap, gap.square(), (gap*t).tanh()/t, (1+(gap*t).square()).log()), dim=3).mean(dim=(1,2))
"""
        + _CONTRAST,
    ),
    "pair_attention": (
        "Learn radial edge weights and pool signals by each sensor’s average edge weight.",
        8,
        """
self.edges = nn.Sequential(nn.Linear(5, 24), nn.SiLU(), nn.Linear(24, 8))
""",
        _DISTANCE
        + """
c = x[:, :, 3]
e = torch.stack((d2, d2.log1p(), (-d2).exp(), c.unsqueeze(2).expand_as(d2),
                 c.unsqueeze(1).expand_as(d2)), dim=3)
mask = torch.eye(n, device=x.device, dtype=torch.bool).unsqueeze(2)
scores = torch.logsumexp(self.edges(e).masked_fill(mask, -1e8), dim=2)
"""
        + _WEIGHTED,
    ),
}

_BLOCKS = {"pool": _POOL, "relations": _RELATIONS}
MENU = {
    card: {key: parts[0] for key, parts in blocks.items()}
    for card, blocks in _BLOCKS.items()
}


def source(card, block, head):
    """Return standalone model code. Arguments select trusted fragments only."""
    _, width, layers, pool = _BLOCKS[card][block]
    final = ""
    if head == "nonlinear":
        layers += f"self.mix = nn.Sequential(nn.Linear({width}, 24), nn.SiLU(), nn.Linear(24, 12), nn.SiLU())\n"
        final = "h = torch.cat((h, self.mix(h)), dim=1)\n"
        width += 12
    elif head != "linear":
        raise ValueError("unknown head")
    return (
        "import torch\nfrom torch import nn\n\n\nclass Correction(nn.Module):\n"
        "    def __init__(self):\n        super().__init__()\n"
        + indent(dedent(layers).lstrip(), "        ")
        + f"        self.readout = nn.Linear({width}, 1)\n\n"
        "    def forward(self, x):\n"
        "        z = x[:, :, 2]\n        n = z.size(1)\n"
        + indent(dedent(pool).strip() + "\n" + final, "        ")
        + "        return self.readout(h)\n"
    )
