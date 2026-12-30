"""Compact, source-bound event scorers for the ranked implementation catalogue.

The record describes an operation, not the entire model. Signal choices,
direction priors, small nuisance terms and output smoothing are local hypotheses.
All indexing uses input categories and position, never a learned identity table.
"""

from textwrap import dedent, indent

from ..reserve import ReviewedBlock


def _head(key, purpose, axes, *, init="", prior=(1.0, 0.4), separate=False):
    if separate:
        # A separate learnable precision for each marginal. The ordered
        # product can give mass to pairs which were never observed together.
        scoring = """precision = 4.0 * (2.0 * self.readout.weight.tanh()).exp()
weights = (features * precision).softmax(1)
category = group.transpose(1, 2) @ weights[..., :1]
variant = weights[..., 1:].transpose(1, 2) @ slot
mass = (category * variant).flatten(1)"""
        setup = """self.readout = nn.Linear(2, 1, bias=False)
nn.init.zeros_(self.readout.weight)"""
    else:
        # Rotation and concentration have different scales. Keep the
        # classifier's overall temperature independent of its direction.
        setup = f"""self.readout = nn.Linear({len(prior)}, 1, bias=False)
with torch.no_grad():
    self.readout.weight.copy_(torch.tensor([{prior!r}]))
self.focus = nn.Parameter(torch.zeros(()))"""
        scoring = """direction = nn.functional.normalize(self.readout.weight, dim=-1)
scores = nn.functional.linear(features, direction)
precision = 4.0 * (2.0 * self.focus.tanh()).exp()
weights = (precision * scores).softmax(1)
item = group.argmax(-1) * slot.size(-1) + slot.argmax(-1)
mass = x.new_zeros(x.size(0), group.size(-1) * slot.size(-1))
mass = mass.scatter_add(1, item, weights.squeeze(-1))"""

    source = f"""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.floor = nn.Parameter(torch.zeros(()))
{indent(setup, "        ")}
{indent(dedent(init).strip(), "        ")}

    def forward(self, x):
        group, slot, event = x.split((8, 8, 4), -1)
        dwell, satisfaction, exposure, price = event.unbind(-1)
{indent(dedent(axes).strip(), "        ")}
{indent(scoring, "        ")}
        # The wrapper normalizes after mixing with a uniform catalogue prior.
        odds = 12.0 * (4.0 * self.floor.tanh()).exp()
        return torch.log1p(odds * mass.size(1) * mass)
"""
    return ReviewedBlock("pointer", key, purpose, source)


BLOCKS = (
    _head(
        "gh-attention-event-bias",
        "Use the final group as a search key. Add a learned dwell bias to group "
        "similarity and attend only to earlier visits. Copy their joint identities.",
        """
        similarity = (group[:, :-1] * group[:, -1:]).sum(-1)
        # Center and scale a categorical match under uniform group frequencies.
        n = group.size(-1)
        affinity = (n * similarity - 1) / (n - 1) ** 0.5
        group, slot = group[:, :-1], slot[:, :-1]
        features = torch.stack((dwell[:, :-1], affinity), -1)
        """,
    ),
    _head(
        "gh-copy-scatter",
        "Use signed dwell times satisfaction and a shared additive component. "
        "Scatter the normalized attention mass for all occurrences to item bins.",
        """
        interaction = dwell * satisfaction
        additive = (dwell + satisfaction) / (2.0 ** 0.5)
        features = torch.stack((interaction, additive), -1)
        """,
    ),
    _head(
        "gh-left-padding",
        "Use a causal, left-padded dwell filter aligned to the next observed "
        "visit. Combine predecessor engagement with destination satisfaction.",
        """
        past = nn.functional.pad(dwell[:, None, :-1], (1, 0))
        kernel = torch.stack((0.1 * self.earlier.tanh(), self.earlier.new_ones(())))
        lag = nn.functional.conv1d(past, kernel.view(1, 1, 2)).squeeze(1)
        group, slot = group[:, 1:], slot[:, 1:]
        features = torch.stack((lag, satisfaction[:, 1:]), -1)
        """,
        init="self.earlier = nn.Parameter(torch.zeros(()))",
    ),
    _head(
        "gh-multi-query-pool",
        "Use two attention heads on position-augmented engagement signals. "
        "Pool categories primarily by satisfaction and variants by dwell. "
        "Multiply their marginal distributions so unseen pairs remain possible.",
        """
        position = self.position[-x.size(1):]
        states = torch.stack((satisfaction, dwell), -1) + 0.02 * position
        mixing = 0.1 * self.cross.tanh()
        projected = states + mixing * states.flip(-1)
        features = 5.0 * torch.tanh(projected / 5.0)
        """,
        init="""
        self.position = nn.Parameter(torch.zeros(12, 2))
        self.cross = nn.Parameter(torch.zeros(2))
        """,
        separate=True,
    ),
    _head(
        "gh-position-mlp",
        "Estimate interest from dwell minus exposure, with satisfaction as a "
        "second signal. A shared two-layer position network can adjust the "
        "attention features to correct small placement nonlinearities.",
        """
        debiased = (dwell - exposure) / (2.0 ** 0.5)
        local = torch.stack((debiased, satisfaction), -1)
        # The attention layer smooths nearly identical engagement patterns.
        dist = (local.unsqueeze(2) - local.unsqueeze(1)).square().sum(-1)
        context = (-dist).softmax(-1) @ local
        features = local + 0.05 * self.adjust(context)
        """,
        init="""
        self.adjust = nn.Sequential(nn.Linear(2, 4), nn.ReLU(), nn.Linear(4, 2))
        nn.init.zeros_(self.adjust[-1].weight)
        nn.init.zeros_(self.adjust[-1].bias)
        """,
    ),
    _head(
        "gh-copy-pointer",
        "Attend by dwell and proximity to the usual basket price. A small "
        "additive tanh attention term conditions these signals on the final visit.",
        """
        proximity = ((2.0 / torch.pi) ** 0.5 - price.abs()) / (1.0 - 2.0 / torch.pi) ** 0.5
        local = torch.stack((dwell, proximity), -1)
        hidden = (local + self.query(local[:, -1:])).tanh()
        features = local + 0.05 * hidden
        """,
        init="""
        self.query = nn.Linear(2, 2, bias=False)
        nn.init.zeros_(self.query.weight)
        """,
    ),
    _head(
        "gh-right-aligned",
        "Attend by satisfaction and chronological recency. Start a learned "
        "right-aligned position embedding at a linear ramp. No elapsed time is assumed.",
        """
        count = self.offset.size(0)
        length = min(x.size(1), count)
        pos = self.ramp + 0.1 * self.offset
        signal = nn.functional.pad(satisfaction[:, -length:], (count - length, 0))
        # Padding carries no pointer mass. Only observed slots enter softmax.
        signal = (torch.stack((signal, torch.zeros_like(signal)), -1) + pos)[:, -length:]
        group, slot = group[:, -length:], slot[:, -length:]
        features = signal
        """,
        init="""
        ramp = torch.linspace(-1, 1, 12)
        ramp = ramp / ramp.square().mean().sqrt()
        self.register_buffer("ramp", torch.stack((torch.zeros_like(ramp), ramp), -1))
        self.offset = nn.Parameter(torch.zeros(12, 2))
        """,
    ),
    _head(
        "gg-count-weighted-session-multigraph",
        "Follow observed outgoing transitions from the last item. Divide edge "
        "counts by total outgoing count, smoothing across source variants of "
        "the same group. Copy destination items, including repeated successors.",
        """
        same_group = (group[:, :-1] * group[:, -1:]).sum(-1)
        same_item = same_group * (slot[:, :-1] * slot[:, -1:]).sum(-1)
        share = same_item / same_item.sum(1, keepdim=True).clamp_min(1)
        group_share = same_group / same_group.sum(1, keepdim=True).clamp_min(1)
        # Edge multiplicity is recovered by adding mass at the destination.
        features = torch.stack(((share * 12).log1p(), (group_share * 12).log1p()), -1)
        group, slot = group[:, 1:], slot[:, 1:]
        """,
        prior=(0.5, 1.0),
    ),
)
