"""Reviewed, zero-start corrections for Hard Discovery.

The agent selects a scoped mechanism by name. Every line of emitted model
code comes from the templates here. A correction returns raw score changes;
the composing agent handles the leader and any output normalization.
"""

from textwrap import dedent, indent

# Each pair is the constructor and forward body for a small residual branch.
_DNN = {
    "dcn": (
        """
        self.cross = nn.ModuleList([nn.Linear(8, 8) for _ in range(2)])
        self.readout = nn.Linear(8, 1)
        """,
        """
        z = x
        for layer in self.cross:
            z = z + x * layer(z)
        return self.readout(z).squeeze(-1)
        """,
    ),
    "deepsets": (
        """
        self.encode = nn.Sequential(nn.Linear(8, 12), nn.GELU())
        self.compare = nn.Sequential(nn.Linear(24, 12), nn.GELU())
        self.readout = nn.Linear(12, 1)
        """,
        """
        items = self.encode(x)
        context = items.sum(1, keepdim=True).expand_as(items)
        return self.readout(self.compare(torch.cat((items, context), -1))).squeeze(-1)
        """,
    ),
}

_GR = {
    "pointer": (
        """
        self.keys = nn.Linear(20, 8)
        self.query = nn.Linear(20, 8)
        self.readout = nn.Linear(8, 1)
        """,
        """
        # Eight position distributions, scattered into group-major item order.
        group, slot, _ = x.split((8, 8, 4), dim=-1)
        items = (group.unsqueeze(-1) * slot.unsqueeze(-2)).flatten(2)
        weights = (self.keys(x) * self.query(x[:, -1:])).softmax(1)
        return self.readout(items.transpose(1, 2) @ weights).squeeze(-1)
        """,
    ),
    "gru4rec": (
        """
        self.session = nn.GRU(20, 16, batch_first=True)
        self.readout = nn.Linear(16, 64)
        """,
        """
        _, state = self.session(x)
        return self.readout(state[-1])
        """,
    ),
}

_SETS = {
    "pool": (
        """
        self.encode = nn.Sequential(nn.Linear(4, 12), nn.SiLU())
        self.readout = nn.Linear(48, 1)
        """,
        """
        h = self.encode(x)
        stats = (h.mean(1), h.var(1, unbiased=False), h.amin(1), h.amax(1))
        return self.readout(torch.cat(stats, -1))
        """,
    ),
    "relations": (
        """
        self.pairs = nn.Sequential(nn.Linear(8, 12), nn.SiLU(), nn.Linear(12, 8), nn.SiLU())
        self.readout = nn.Linear(8, 1)
        """,
        """
        delta = x[:, None, :, :] - x[:, :, None, :]
        pairs = torch.cat((x[:, :, None, :].expand_as(delta), delta), -1)
        return self.readout(self.pairs(pairs).mean((1, 2)))
        """,
    ),
}


def _ngram(*, byte_input):
    embed = (
        "self.embed = nn.Embedding(129, 12)"
        if byte_input
        else "self.embed = nn.Identity()"
    )
    return (
        f"""
        {embed}
        self.bank = nn.ModuleList([nn.Conv1d({12 if byte_input else 2}, 8, k) for k in (2, 3, 5)])
        self.readout = nn.Linear(96, {2 if byte_input else 1})
        """,
        """
        z = self.embed(x).transpose(1, 2)
        features = []
        for conv in self.bank:
            h = torch.nn.functional.gelu(conv(z))
            features.extend((h[:, :, 0], h[:, :, -1], h.mean(-1), h.amax(-1)))
        return self.readout(torch.cat(features, -1))
        """,
    )


_SLM = {
    "relative": (
        """
        self.embed = nn.Embedding(129, 12)
        self.qkv = nn.Linear(12, 36)
        self.bias = nn.Embedding(47, 1)
        self.readout = nn.Linear(36, 2)
        """,
        """
        q, k, v = self.qkv(self.embed(x)).chunk(3, -1)
        pos = torch.arange(x.size(1), device=x.device)
        offsets = pos[None, :] - pos[:, None] + 23
        logits = q @ k.transpose(1, 2) / (12 ** 0.5) + self.bias(offsets).squeeze(-1)
        h = logits.softmax(-1) @ v
        return self.readout(torch.cat((h[:, 0], h.mean(1), h[:, -1]), -1))
        """,
    ),
    "ngram": _ngram(byte_input=True),
}

_TEMPORAL = {
    "fedformer": (
        """
        self.mix = nn.Sequential(nn.Linear(78, 16), nn.SiLU())
        self.readout = nn.Linear(16, 1)
        """,
        """
        spectrum = torch.fft.rfft(x, dim=1, norm="ortho")
        z = torch.cat((spectrum.real, spectrum.imag, spectrum.abs()), -1)
        return self.readout(self.mix(z.flatten(1)))
        """,
    ),
    "ngram": _ngram(byte_input=False),
}

_TABULAR = {
    "fourier": (
        """
        self.register_buffer("frequency", torch.tensor([1., 2., 4., 8.]))
        self.mix = nn.Sequential(nn.Linear(128, 16), nn.SiLU())
        self.readout = nn.Linear(16, 1)
        """,
        """
        phase = x.unsqueeze(-1) * self.frequency
        z = torch.cat((phase.sin(), phase.cos()), -1).flatten(1)
        return self.readout(self.mix(z))
        """,
    ),
    "film": (
        """
        self.condition = nn.Linear(4, 24)
        self.features = nn.Linear(12, 12)
        self.readout = nn.Linear(12, 1)
        """,
        """
        scale, shift = self.condition(x[:, :4]).chunk(2, -1)
        z = self.features(x[:, 4:]) * (1 + scale.tanh()) + shift
        return self.readout(torch.nn.functional.silu(z))
        """,
    ),
}

_VISION = {
    "resnet": (
        """
        self.first = nn.Conv2d(CHANNELS, 8, 3, padding=1)
        self.block = nn.Sequential(nn.Conv2d(8, 8, 3, padding=1), nn.SiLU(), nn.Conv2d(8, 8, 3, padding=1))
        self.readout = nn.Conv2d(8, 1, 1)
        """,
        """
        h = self.first(x)
        return self.readout(h + self.block(h)).flatten(1)
        """,
    ),
    "channel": (
        """
        self.encode = nn.Sequential(nn.Conv2d(CHANNELS, 12, 3, padding=1), nn.SiLU())
        self.gate = nn.Sequential(nn.Linear(12, 4), nn.SiLU(), nn.Linear(4, 12), nn.Sigmoid())
        self.readout = nn.Conv2d(12, 1, 1)
        """,
        """
        h = self.encode(x)
        weights = self.gate(h.mean((2, 3)))
        return self.readout(h * weights[:, :, None, None]).flatten(1)
        """,
    ),
}

_PARTIAL = (
    """
    self.layers = nn.ModuleList([nn.Conv2d(1, 8, 3, padding=1, bias=False),
                                 nn.Conv2d(8, 8, 3, padding=1, bias=False)])
    self.readout = nn.Conv2d(8, 1, 1)
    """,
    """
    h, mask = x[:, :1], x[:, 1:2]
    for conv in self.layers:
        count = torch.nn.functional.avg_pool2d(mask, 3, stride=1, padding=1) * 9
        mask_next = (count > 0).to(x.dtype)
        h = conv(h * mask) * (9 / count.clamp_min(1)) * mask_next
        h, mask = torch.nn.functional.silu(h), mask_next
    return self.readout(h).flatten(1)
    """,
)

# Restrict constants and special interpretations (the visibility mask) to
# matching public packet schemas. No per-task answers or trainable weights.
_TEMPLATES = {
    ("dnn", (16, 8)): _DNN,
    ("gr", (12, 20)): _GR,
    ("sets", (10, 4)): _SETS,
    ("slm", (24,)): _SLM,
    ("temporal", (24, 2)): _TEMPORAL,
    ("tabular", (16,)): _TABULAR,
    ("vision", (1, 8, 8)): _VISION,
    ("vision", (2, 8, 8)): {**_VISION, "partial": _PARTIAL},
    ("vision", (3, 8, 8)): _VISION,
}


def supported(family: str, shape: tuple[int, ...]) -> tuple[str, ...]:
    """Return the card IDs the agent can implement for this input schema."""
    return tuple(_TEMPLATES.get((family, tuple(shape)), ()))


def source(family: str, shape: tuple[int, ...], card: str) -> str:
    """Compile only a registered card into a standalone trainable branch."""
    if card not in supported(family, shape):
        raise ValueError("Unsupported correction for this input schema")
    init, forward = _TEMPLATES[family, tuple(shape)][card]
    # Only the validated channel count varies between vision packets.
    init = init.replace("CHANNELS", str(int(shape[0])))
    return (
        """import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
"""
        + indent(dedent(init).strip(), "        ")
        + """
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, x):
"""
        + indent(dedent(forward).strip(), "        ")
        + "\n"
    )
