"""Boundary-conditioned byte classifiers. The generated modules are self-contained."""

# Each fragment is ordered by distance from the prediction site. In particular
# the two sides of a gap are never spliced into a fictitious contiguous n-gram.
_FRAGMENTS = {
    "end": ("x.flip(1)",),
    "start": ("x",),
    "18": ("x[:, :18].flip(1)", "x[:, 18:]"),
    "12": ("x[:, :12].flip(1)", "x[:, 12:]"),
}
_SITES = {
    "end": "After byte 24",
    "start": "Before byte 1",
    "18": "At the 18/6 gap",
    "12": "At the 12/12 gap",
}
MENU = {
    "ngram": {
        k: site + ", pool anchored and window-wide byte/class 3- and 5-grams."
        for k, site in _SITES.items()
    },
    "relative": {
        k: site + ", use nearby bytes to attend to pairs by content and distance."
        for k, site in _SITES.items()
    },
}


def _byte_types():
    # A coarse side channel shares evidence across unfamiliar words and names.
    groups = (
        b"abcdefghijklmnopqrstuvwxyz",
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        b"0123456789",
        b" ",
        b"\t\v\f",
        b"\r\n",
        b"([{",
        b")]}",
        b"'\x22`",
        b".,;:",
        b"+-*/%~^&|",
        b"!=<>",
        b"_",
        b"\\",
        b"#@$?",
        bytes([128]),
    )
    return tuple(
        next((i for i, group in enumerate(groups, 1) if b in group), 0)
        for b in range(129)
    )


_PREAMBLE = f"""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("kind", torch.tensor({_byte_types()!r}, dtype=torch.long))
        self.raw = nn.Embedding(129, 12)
        self.shape = nn.Embedding(17, 8)
"""

_CONV_INIT = """        self.trigram = nn.Conv1d(20, 32, 3)
        self.fivegram = nn.Conv1d(32, 24, 3)
"""
_CONV_BODY = """
    def _encode(self, u):
        # Right padding keeps the first kernel anchored to the boundary.
        a = nn.functional.gelu(self.trigram(nn.functional.pad(u.transpose(1, 2), (0, 2))))
        b = nn.functional.gelu(self.fivegram(nn.functional.pad(a, (0, 2))))
        return torch.cat((u[:, :3].flatten(1), a[:, :, 0], b[:, :, 0],
                          a.amax(2), b.amax(2), u.mean(1)), 1)
"""

_RELATIVE_INIT = """        self.query = nn.Linear(%d, 32)
        self.key = nn.Linear(40, 32, bias=False)
        self.value = nn.Linear(40, 48)
        distance = torch.arange(24, dtype=torch.float32).log1p()
        self.bias = nn.Parameter(-distance[:, None] * torch.tensor([0., 0.5, 1.5, 2.5]))
"""
_RELATIVE_BODY = """
    def _encode(self, u, query):
        batch, length, _ = u.shape
        pair = torch.cat((u, nn.functional.pad(u[:, 1:], (0, 0, 0, 1))), 2)
        keys = self.key(pair).reshape(batch, length, 4, 8)
        values = self.value(pair).reshape(batch, length, 4, 12)
        scores = (keys * query).sum(3) * (8 ** -0.5) + self.bias[:length]
        pooled = (scores.softmax(1).unsqueeze(3) * values).sum(1).flatten(1)
        return torch.cat((u[:, :3].flatten(1), pooled, u.amax(1), u.mean(1)), 1)
"""

_EMBED = """
    def _embed(self, x):
        return torch.cat((self.raw(x), self.shape(self.kind[x])), 2)

    def forward(self, x):
"""


def source(card, block, head):
    """Return a classifier using only fixed code fragments and derived dimensions."""
    if (
        type(card) is not str
        or card not in MENU
        or type(block) is not str
        or block not in _FRAGMENTS
        or type(head) is not str
        or head not in ("linear", "nonlinear")
    ):
        raise ValueError("Unknown byte classifier option")
    parts = _FRAGMENTS[block]
    names = ("left", "right") if len(parts) == 2 else ("context",)
    forward = _EMBED + "".join(
        f"        {name} = self._embed({expr})\n" for name, expr in zip(names, parts)
    )
    if card == "ngram":
        init, body, width = _CONV_INIT, _CONV_BODY, 192 * len(parts)
        encoded = [f"self._encode({n})" for n in names]
    else:
        init = _RELATIVE_INIT % (60 * len(parts))
        body, width = _RELATIVE_BODY, 148 * len(parts)
        anchors = ", ".join(n + "[:, :3].flatten(1)" for n in names)
        if len(parts) == 2:
            anchors = "torch.cat((" + anchors + "), 1)"
        forward += f"        query = self.query({anchors}).reshape(-1, 1, 4, 8)\n"
        encoded = [f"self._encode({n}, query)" for n in names]
    features = (
        encoded[0] if len(parts) == 1 else "torch.cat((" + ", ".join(encoded) + "), 1)"
    )
    init += f"        self.norm = nn.LayerNorm({width})\n"
    forward += f"        z = self.norm({features})\n"
    if head == "nonlinear":
        init += f"        self.mix = nn.Sequential(nn.Linear({width}, 48), nn.SiLU())\n"
        forward += "        z = torch.cat((z, self.mix(z)), 1)\n"
        width += 48
    init += f"        self.readout = nn.Linear({width}, 2)\n"
    return _PREAMBLE + init + body + forward + "        return self.readout(z)\n"
