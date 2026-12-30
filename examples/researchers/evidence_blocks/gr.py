"""Evidence-selected event pointers for histories with two categorical fields.

The pointer paper supplies position attention. Each entry implements the
operation named by its record. Feature choices, initial weights, addressing
and uniform smoothing are local hypotheses. Group and slot numbers serve as
addresses only. Relabeling either vocabulary permutes the output accordingly.
"""

from textwrap import dedent, indent

from ..reserve import ReviewedBlock

_JOINT = """mass = (group.transpose(1, 2) @ (slot * attention)).flatten(1)"""

_SCATTER = """item = group.argmax(-1) * slot.size(-1) + slot.argmax(-1)
mass = x.new_zeros(x.size(0), group.size(-1) * slot.size(-1))
mass = mass.scatter_add(1, item, attention.squeeze(-1))"""

_MARGINALS = """category = group.transpose(1, 2) @ attention[..., :1]
variant = attention[..., 1:].transpose(1, 2) @ slot
mass = (category * variant).flatten(1)"""


def _pointer(name, description, weights, score, *, setup="", pool=_JOINT):
    """Emit an independent, executable position scorer with fixed input semantics."""
    source = f"""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.readout = nn.Linear({len(weights[0])}, {len(weights)}, bias=False)
        with torch.no_grad():
            self.readout.weight.copy_(torch.tensor({weights!r}))
        self.background = nn.Parameter(torch.zeros(()))
{indent(dedent(setup).strip(), "        ")}

    def forward(self, x):
        group, slot, events = x.split((8, 8, 4), -1)
        dwell, satisfaction, exposure, price = events.unbind(-1)
{indent(dedent(score).strip(), "        ")}
        attention = (3.0 * scores).softmax(dim=1)
{indent(pool, "        ")}

        # For a catalog of C items, the final log-softmax recovers a mixture
        # of the pooled mass and a uniform 1/C background with learned odds.
        odds = (3.0 - self.background).clamp(-6, 6).exp()
        return (mass.size(1) * odds * mass).log1p()
"""
    return ReviewedBlock(
        card="pointer",
        name=name,
        description=description
        + " Mix the resulting item distribution with a learned uniform background.",
        source=source,
    )


BLOCKS = (
    _pointer(
        "gh-copy-pointer",
        "Use additive tanh attention between each visit and the last visit. "
        "Include group agreement and a separate indicator for the last position "
        "so a group match need not imply copying the last item.",
        [[1.5, 0.25, 1.0, -1.0]],
        """
        agreement = (group * group[:, -1:]).sum(-1)
        last = torch.arange(x.size(1), device=x.device) == x.size(1) - 1
        states = torch.stack((dwell, satisfaction, agreement, last.expand_as(dwell)), -1)
        keys = self.key(states)
        query = self.query(events[:, -1:, :2])
        scores = self.readout((keys + query).tanh())
        """,
        setup="""
        self.key = nn.Linear(4, 4, bias=False)
        self.query = nn.Linear(2, 4, bias=False)
        with torch.no_grad():
            self.key.weight.copy_(0.5 * torch.eye(4))
            self.query.weight.mul_(0.2)
        """,
    ),
    _pointer(
        "gh-copy-scatter",
        "Use a shared linear attention score over dwell, satisfaction, their "
        "product, exposure and absolute price. Scatter-add position probabilities "
        "into joint item bins, preserving mass from every repeat.",
        [[0.6, 0.3, 0.2, -0.1, -0.1]],
        """
        fields = torch.stack(
            (dwell, satisfaction, dwell * satisfaction, exposure, price.abs()), -1
        )
        scores = self.readout(fields)
        """,
        pool=_SCATTER,
    ),
    _pointer(
        "gh-attention-event-bias",
        "Use the final group as a proxy target for earlier visits. Add a "
        "learned event bias from exposure-adjusted dwell, satisfaction and "
        "price distance to scaled group similarity.",
        [[0.6, 0.2, -0.1]],
        """
        query = group[:, -1:]
        group, slot = group[:, :-1], slot[:, :-1]
        similarity = (group @ query.transpose(1, 2)) / group.size(-1) ** 0.5
        fields = torch.stack((dwell - exposure, satisfaction, price.abs()), -1)
        scores = self.scale * similarity + self.readout(fields[:, :-1])
        """,
        setup="self.scale = nn.Parameter(torch.ones(()))",
    ),
    _pointer(
        "gh-multi-query-pool",
        "Add learned positions to two engagement channels, project with tanh "
        "and learn two attention queries. Pool group and slot indicators "
        "separately and multiply the marginals to admit unseen item pairs.",
        [[2.0, 0.0], [0.0, 2.0]],
        """
        states = torch.stack((satisfaction, dwell), -1)
        keys = self.key(states + self.position[-x.size(1):]).tanh()
        scores = self.readout(keys)
        """,
        setup="""
        self.position = nn.Parameter(torch.zeros(12, 2))
        self.key = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.key.weight.copy_(0.5 * torch.eye(2))
        """,
        pool=_MARGINALS,
    ),
    _pointer(
        "gh-position-mlp",
        "Attend to earlier and current visits with similar engagement. Apply a "
        "shared two-layer ReLU network to each attended vector as a residual "
        "on dwell, satisfaction and their interaction before copying.",
        [[0.2, 0.2, 0.8]],
        """
        fields = torch.stack((dwell, satisfaction, dwell * satisfaction), -1)
        similarity = (fields @ fields.transpose(1, 2)) / fields.size(-1) ** 0.5
        future = torch.ones_like(similarity, dtype=torch.bool).triu(1)
        weights = similarity.masked_fill(future, -torch.inf).softmax(-1)
        scores = self.readout(fields + self.mix(weights @ fields))
        """,
        setup="""
        self.mix = nn.Sequential(nn.Linear(3, 6), nn.ReLU(), nn.Linear(6, 3))
        nn.init.zeros_(self.mix[-1].weight)
        nn.init.zeros_(self.mix[-1].bias)
        """,
    ),
    _pointer(
        "gh-decayed-support",
        "Treat groups as interest clusters. Sum exponentially age-discounted "
        "visits per group and combine log support with satisfaction and recency "
        "for each visit in the group.",
        [[0.8, 0.4, 0.1]],
        """
        age = torch.arange(x.size(1), device=x.device, dtype=x.dtype).flip(0)
        decay = nn.functional.softplus(self.rate)
        support = (group * (-decay * age).exp()[:, None]).sum(1)
        local = (group * support.unsqueeze(1)).sum(-1).clamp_min(1e-6).log()
        recency = -age.expand_as(satisfaction) / x.size(1)
        scores = self.readout(torch.stack((satisfaction, recency, local), -1))
        """,
        setup="self.rate = nn.Parameter(torch.tensor(-1.5))",
    ),
    _pointer(
        "gh-left-padding",
        "Apply a left-padded causal filter to prefix dwell. Align each output "
        "with the next observed item and use destination satisfaction to score "
        "the observed transitions.",
        [[0.8, 0.3]],
        """
        prefix = dwell[:, None, :-1]
        pad = (self.causal.kernel_size[0] - 1) * self.causal.dilation[0]
        history = self.causal(nn.functional.pad(prefix, (pad, 0))).squeeze(1)
        group, slot = group[:, 1:], slot[:, 1:]
        scores = self.readout(torch.stack((history, satisfaction[:, 1:]), -1))
        """,
        setup="""
        self.causal = nn.Conv1d(1, 1, kernel_size=2, dilation=2, bias=False)
        with torch.no_grad():
            self.causal.weight.copy_(torch.tensor([[[0.0, 1.0]]]))
        """,
    ),
    _pointer(
        "gh-right-aligned",
        "Right-align up to twelve events and add a learned embedding at each "
        "slot to satisfaction and dwell. Mask padding before attention and "
        "start with a mild preference for recent events.",
        [[0.8, 0.1]],
        """
        count = self.position.size(0)
        recent = x[:, -count:]
        padded = nn.functional.pad(recent, (0, 0, count - recent.size(1), 0))
        group, slot, events = padded.split((8, 8, 4), -1)
        states = events[..., :2].flip(-1) + self.position
        padding = group.sum(-1, keepdim=True) == 0
        scores = self.readout(states).masked_fill(padding, -torch.inf)
        """,
        setup="""
        trend = torch.linspace(-0.5, 0.5, 12)
        self.position = nn.Parameter(torch.stack((trend, torch.zeros_like(trend)), -1))
        """,
    ),
)
