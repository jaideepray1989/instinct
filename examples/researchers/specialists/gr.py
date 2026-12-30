"""Source templates for event-based and recurrent item rankers."""

from textwrap import indent

# Name -> (description, additional channels, row feature construction).
_BLOCKS = {
    "aligned": (
        "Keep the four signals aligned with each visit, its position and pair frequency.",
        0,
        "",
    ),
    "anchor": (
        "Compare each visit's group, slot and item with the last visit and condition its signals on those matches.",
        17,
        """matches = torch.cat([(key * key[:, -1:]).sum(-1, keepdim=True)
                     for key in (group, slot, pair)], dim=-1)
last = (time == 1).to(x.dtype)
cross = (matches.unsqueeze(-1) * signals.unsqueeze(-2)).flatten(2)
features.extend([matches, cross, last, matches[..., :1] * time])
""",
    ),
    "engagement": (
        "Expand dwell and satisfaction into signed products, magnitudes, squares and quadrant interactions.",
        9,
        """both = signals[..., :2]
positive, negative = both.relu(), (-both).relu()
d = torch.cat([positive[..., :1], negative[..., :1]], -1)
s = torch.cat([positive[..., 1:], negative[..., 1:]], -1)
quadrants = (d.unsqueeze(-1) * s.unsqueeze(-2)).flatten(2)
features.extend([dwell * satisfaction, both.abs(), both.square(), quadrants])
""",
    ),
    "lag": (
        "Attach preceding visit signals, their interactions and transition indicators to each destination.",
        10,
        """prior = torch.cat([torch.zeros_like(x[:, :1]), x[:, :-1]], dim=1)
past = prior[..., 16:]
pd, ps, pe, pp = past.chunk(4, -1)
features.extend([past, pd * ps, pd * pe, pp.abs(),
                 prior[..., :8].sum(-1, keepdim=True),
                 (group * prior[..., :8]).sum(-1, keepdim=True),
                 (slot * prior[..., 8:16]).sum(-1, keepdim=True)])
""",
    ),
    "factors": (
        "Pool sums, means and peak signals by group and slot independently, then combine their learned logits.",
        1,
        "features.append(dwell * satisfaction)\n",
    ),
    "exposure": (
        "Model exposure curvature and interactions with engagement, including within-session centered exposure.",
        7,
        """relative = exposure - exposure.mean(1, keepdim=True)
both = signals[..., :2]
features.extend([exposure.square(), both * exposure, both * relative,
                 both * exposure.sigmoid()])
""",
    ),
    "price": (
        "Use signed price, distance, curvature and smooth proximity with engagement interactions.",
        7,
        """distance = price.abs()
proximity = (-price.square()).exp()
both = signals[..., :2]
features.extend([distance, price.square(), proximity,
                 both * distance, both * proximity])
""",
    ),
    "recency": (
        "Use several positional scales and vary the influence of each observed signal over time.",
        11,
        """recent = time.square()
features.extend([recent, recent.square(), recent.pow(4),
                 signals * time, signals * recent])
""",
    ),
    "repeats": (
        "Count earlier and later matches at group, slot and item level and pool same-item signals.",
        10,
        """for key in (group, slot, pair):
    same = torch.bmm(key, key.transpose(1, 2))
    features.extend([same.tril(-1).sum(-1, keepdim=True),
                     same.triu(1).sum(-1, keepdim=True)])
features.append(torch.bmm(same, signals) / frequency.clamp_min(1))
""",
    ),
}

# Both encoders retain the event-to-item correspondence. The recurrent path
# also exposes prefix states and their interaction with the session state.
_ENCODERS = {
    "pointer": ("", "", 0),
    "gru4rec": (
        "self.gru = nn.GRU(width + 16, 16, batch_first=True)\n",
        """states, _ = self.gru(torch.cat([x[..., :16], rows], dim=-1))
rows = torch.cat([rows, states, states * states[:, -1:]], dim=-1)
""",
        32,
    ),
}

_HEADS = {
    "linear": ("", ""),
    "nonlinear": (
        """self.hidden = nn.Sequential(nn.Linear(width, 32), nn.SiLU(),
                            nn.Linear(32, 16), nn.SiLU())
width += 16
""",
        "rows = torch.cat([rows, self.hidden(rows)], dim=-1)\n",
    ),
}

MENU = {card: {name: block[0] for name, block in _BLOCKS.items()} for card in _ENCODERS}

_BASE = """group, slot = x[..., :8], x[..., 8:16]
pair = (group.unsqueeze(-1) * slot.unsqueeze(-2)).flatten(2)
signals = x[..., 16:20]
dwell, satisfaction, exposure, price = signals.chunk(4, -1)
one = torch.ones_like(dwell)
time = one.cumsum(dim=1) / x.shape[1]
frequency = torch.bmm(pair, pair.sum(dim=1).unsqueeze(-1))
features = [one, signals, 2 * time - 1, frequency - 1]
"""

_MARGINALS = """keys = torch.cat([group, slot], dim=-1).transpose(1, 2)
totals = torch.bmm(keys, rows)
means = totals / keys.sum(-1, keepdim=True).clamp_min(1)
missing = (keys == 0).unsqueeze(-1)
peaks = signals.unsqueeze(1).masked_fill(missing, -torch.inf).amax(dim=2)
peaks = peaks.masked_fill(missing.all(dim=2), 0)
rows = torch.cat([totals, means, peaks], dim=-1)
"""

_JOINT = """scores = self.readout(rows) * 6
return (scores[:, :8, 0, None] + scores[:, None, 8:, 1]).flatten(1)
"""

_POINT = """scores = self.readout(rows).transpose(1, 2) * 6
keys = pair.transpose(1, 2)
# Within each item, give higher-scoring visits more weight. For an
# unseen item the incidence vector is zero, so its contribution is zero.
attention = scores.masked_fill(keys == 0, -1e4).softmax(dim=-1)
return (keys * attention * scores).sum(dim=-1)
"""


def source(card, block, head):
    """Construct a self-contained module exclusively from predefined choices."""
    enc_init, encode, extra = _ENCODERS[card]
    _, channels, features = _BLOCKS[block]
    head_init, project = _HEADS[head]
    factorized = block == "factors"
    init = f"super().__init__()\nwidth = {7 + channels}\n" + enc_init
    if extra:
        init += f"width += {extra}\n"
    if factorized:
        init += "width = 2 * width + 4\n"
    init += head_init + f"self.readout = nn.Linear(width, {2 if factorized else 1})\n"
    init += "nn.init.normal_(self.readout.weight, std=0.01)\n"
    init += "nn.init.zeros_(self.readout.bias)\n"
    body = _BASE + features + "rows = torch.cat(features, dim=-1)\n" + encode
    if factorized:
        body += _MARGINALS
    body += project + (_JOINT if factorized else _POINT)
    return (
        "import torch\nfrom torch import nn\n\n\nclass Correction(nn.Module):\n"
        "    def __init__(self):\n"
        + indent(init, "        ")
        + "\n    def forward(self, x):\n"
        + indent(body, "        ")
    )
