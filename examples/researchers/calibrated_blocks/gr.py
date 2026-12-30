"""Position attention with a shared calibration and task-specific visit features."""

from textwrap import dedent, indent

from ..ranked_blocks.gr import BLOCKS as _RANKED
from ..reserve import ReviewedBlock


def _pointer(name, description, width, features):
    """Expand the reviewed features into a standalone single-pointer module."""
    source = f"""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.readout = nn.Linear({width}, 1, bias=False)
        nn.init.zeros_(self.readout.weight)
        self.focus = nn.Parameter(torch.zeros(()))
        self.log_odds = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        groups, slots, signals = x.split((8, 8, 4), -1)
        dwell, rating, exposure, price = signals.unbind(-1)
{indent(dedent(features).strip(), "        ")}

        # A smooth norm gives uniform attention a finite initial slope. Keep
        # the scale common across sessions so a close contest stays close.
        scores = self.readout(features)
        radius = (self.readout.weight.square().sum() + 0.125 ** 2).sqrt()
        precision = 1.0 + 8.0 * (4.0 * self.focus - 1.0).sigmoid()
        gaps = (scores.amax(1, keepdim=True) - scores) * (precision / radius)

        # Integrate each visit's Gaussian density times the CDFs of all
        # its competitors. The grid is centered on the leading score.
        grid = torch.linspace(-4, 4, 17, device=x.device, dtype=x.dtype)
        z = gaps.unsqueeze(-1) + grid
        log_cdf = (0.5 * torch.erfc(-z / 2.0 ** 0.5)).log()
        others = log_cdf.sum(1, keepdim=True) - log_cdf
        log_win = (others - 0.5 * z.square()).logsumexp(-1)
        attention = log_win.softmax(1)

        # Sum the visits to each joint item, then express the mixture as
        # log lift over a uniform catalog. The wrapper normalizes once.
        mass = torch.bmm(groups.transpose(1, 2), slots * attention).flatten(1)
        odds = attention.size(1) * (2.0 * self.log_odds).exp()
        return torch.log1p(mass.clamp_min(0) * mass.size(1) * odds)
"""
    return (
        ReviewedBlock(
            card="pointer",
            name=name,
            description=(
                description
                + " Learn a bounded precision for Gaussian competition over visits. "
                "Sum position attention for repeated items and learn the odds "
                "of this distribution against a uniform catalog."
            ),
            source=source,
        ),
    )


BLOCKS = {
    "discovery.gr.comeback": _pointer(
        "conditional_browse_pointer",
        "Use the final group as a query over earlier visits. Standardize group "
        "agreement for a uniform catalog and let a small interaction adjust the "
        "dwell slope for matches. Dwell still separates visits with no match.",
        3,
        """
        query = groups[:, -1:]
        groups, slots, dwell = groups[:, :-1], slots[:, :-1], dwell[:, :-1]
        same = (groups * query).sum(-1)
        count = groups.size(-1)
        match = (count * same - 1.0) / (count - 1.0) ** 0.5
        features = torch.stack((dwell, match, 0.125 * dwell * match), -1)
        """,
    ),
    "discovery.gr.coupled-signals": _pointer(
        "symmetric_interaction_pointer",
        "Align the signed dwell and satisfaction product with a unit-scale "
        "shared level. Give the difference a smaller scale so the readout can "
        "break symmetry while favoring a common main effect.",
        3,
        """
        agreement = dwell * rating
        level = (dwell + rating) / 2.0 ** 0.5
        contrast = (dwell - rating) / 2.0 ** 0.5
        features = torch.stack((agreement, level, 0.25 * contrast), -1)
        """,
    ),
    "discovery.gr.follow-through": _pointer(
        "boundary_transition_pointer",
        "Route earlier dwell to its successor alongside destination satisfaction. "
        "A small boundary feature lets the readout distinguish missing history "
        "from a predecessor with average dwell.",
        3,
        """
        start = torch.zeros_like(dwell[:, :1])
        previous = torch.cat((start, dwell[:, :-1]), 1)
        first = torch.cat((torch.ones_like(start), torch.zeros_like(dwell[:, 1:])), 1)
        features = torch.stack((previous, rating, 0.5 * first), -1)
        """,
    ),
    "discovery.gr.intent-blend": _RANKED["discovery.gr.intent-blend"],
    "discovery.gr.organic-click": _RANKED["discovery.gr.organic-click"],
    "discovery.gr.price-fit": _pointer(
        "orthogonal_price_pointer",
        "Pair dwell with standardized absolute price distance. Add a smaller "
        "quadratic term after removing its linear projection on distance under "
        "a standard normal price model. This lets the price penalty bend "
        "without duplicating the main distance feature.",
        3,
        """
        # For a standard normal price, E|p| and Cov(|p|, p^2) coincide.
        mean = (2.0 / torch.pi) ** 0.5
        spread = (1.0 - mean ** 2) ** 0.5
        distance = (price.abs() - mean) / spread
        curvature = price.square() - 1.0 - (mean / spread) * distance
        features = torch.stack((dwell, distance, 0.25 * curvature), -1)
        """,
    ),
    "discovery.gr.return-window": _pointer(
        "curved_recency_pointer",
        "Keep satisfaction attached to its item. Learn a recency slope on "
        "unit-scale chronological positions and a smaller quadratic adjustment "
        "orthogonal to that slope, so the most recent events can have a "
        "different marginal effect.",
        3,
        """
        t = torch.linspace(-1, 1, x.size(1), device=x.device, dtype=x.dtype)
        time = (t / t.square().mean().sqrt()).expand_as(rating)
        bend = time.square() - 1.0
        features = torch.stack((rating, time, 0.125 * bend), -1)
        """,
    ),
}
