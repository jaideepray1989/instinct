"""Two-signal position pointers for short recommendation training runs."""

from textwrap import dedent, indent

from ..ranked_blocks.gr import BLOCKS as _RANKED
from ..reserve import ReviewedBlock


def _pointer(name, description, features):
    """Keep visit selection and catalog pooling identical across feature pairs."""
    source = f"""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.readout = nn.Linear(2, 1, bias=False)
        nn.init.zeros_(self.readout.weight)
        self.log_odds = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        groups, slots, signals = x.split((8, 8, 4), -1)
        dwell, rating, exposure, price = signals.unbind(-1)
{indent(dedent(features).strip(), "        ")}

        # Start uniform with a finite slope. Bound the effective weight
        # norm while preserving the direction and cross-session gaps.
        radius = (self.readout.weight.square().sum() + 0.125 ** 2).sqrt()
        attention = (self.readout(features) * (8.0 / radius)).softmax(1)
        mass = torch.bmm(groups.transpose(1, 2), slots * attention).flatten(1)

        # Each item receives the same background mass. The outer model
        # normalizes the resulting logits over the full catalog.
        odds = attention.size(1) * (4.0 * self.log_odds).exp()
        return torch.log1p(mass * mass.size(1) * odds)
"""
    return (
        ReviewedBlock(
            card="pointer",
            name=name,
            description=(
                description
                + " Learn two weights from uniform position attention with a "
                "smooth bound on their joint scale. Sum softmax mass for "
                "repeated items and learn a shared catalog background."
            ),
            source=source,
        ),
    )


BLOCKS = {
    "discovery.gr.comeback": _pointer(
        "browse_match_softmax_pointer",
        "Query earlier visits with the final group. Pair dwell with agreement "
        "standardized under uniform group draws, so rare matches have a usable "
        "scale and dwell can still distinguish visits when none match.",
        """
        query = groups[:, -1:]
        groups, slots = groups[:, :-1], slots[:, :-1]
        same = (groups * query).sum(-1)
        count = groups.size(-1)
        match = (count * same - 1.0) / (count - 1.0) ** 0.5
        features = torch.stack((dwell[:, :-1], match), -1)
        """,
    ),
    "discovery.gr.coupled-signals": _pointer(
        "symmetric_product_softmax_pointer",
        "Pair the signed dwell and satisfaction product with their normalized "
        "sum. The product allows reversals and the sum distinguishes two highs "
        "from two lows while sharing the main effect across signals.",
        """
        product = dwell * rating
        level = (dwell + rating) / 2.0 ** 0.5
        features = torch.stack((product, level), -1)
        """,
    ),
    "discovery.gr.follow-through": _pointer(
        "successor_softmax_pointer",
        "Attach the preceding dwell to the destination and pair it with that "
        "visit's satisfaction. Use neutral dwell at the opening boundary so "
        "the first visit can still contribute its own satisfaction.",
        """
        previous = torch.cat((torch.zeros_like(dwell[:, :1]), dwell[:, :-1]), 1)
        features = torch.stack((previous, rating), -1)
        """,
    ),
    "discovery.gr.intent-blend": _RANKED["discovery.gr.intent-blend"],
    "discovery.gr.organic-click": _RANKED["discovery.gr.organic-click"],
    "discovery.gr.price-fit": _pointer(
        "basket_distance_softmax_pointer",
        "Represent price fit by proximity to the basket center, using the "
        "half-normal mean and spread to put it on the scale of dwell. This "
        "shares a slope across both sides of the user's usual price.",
        """
        mean = (2.0 / torch.pi) ** 0.5
        proximity = (mean - price.abs()) / (1.0 - mean ** 2) ** 0.5
        features = torch.stack((dwell, proximity), -1)
        """,
    ),
    "discovery.gr.return-window": _pointer(
        "chronological_softmax_pointer",
        "Pair satisfaction with the standardized chronological position of "
        "the same item. A common recency slope lets the model trade elapsed "
        "steps against satisfaction before pooling visits.",
        """
        time = torch.linspace(-1, 1, x.size(1), dtype=x.dtype, device=x.device)
        recency = (time / time.square().mean().sqrt()).expand_as(rating)
        features = torch.stack((rating, recency), -1)
        """,
    ),
}
