"""Compact session pointers for blind review.

The pointer paper supplies attention over positions. Mechanism IDs identify
related computations. The signal choices, initialization, Gaussian competition
and smoothing below are local hypotheses for short training runs.
"""

from textwrap import dedent, indent

from ..reserve import ReviewedBlock


def _pointer(name, description, keys="", *, dual=False):
    """Emit a standalone module with a common probability model."""
    if dual:
        # Each head has only one key, so its slope is its inverse temperature.
        init = """self.readout = nn.Linear(1, 2, bias=False)
nn.init.zeros_(self.readout.weight)"""
        scoring = """scores = torch.stack((rating, dwell), -1)
precision = (4.0 * self.readout.weight[:, 0]).tanh().exp() * 3.0"""
        pooling = """category = groups.transpose(1, 2) @ attention[..., :1]
variant = attention[..., 1:].transpose(1, 2) @ slots
return (category * variant).flatten(1)"""
    else:
        init = """self.readout = nn.Linear(2, 1, bias=False)
nn.init.constant_(self.readout.weight, 0.125)
self.log_precision = nn.Parameter(torch.zeros(()))"""
        scoring = """# Give standardized keys equal initial weight. Only normalize the
# readout, preserving the magnitude of differences across sessions.
norm = self.readout.weight.square().sum().clamp_min(1e-6).sqrt()
scores = self.readout(features) / norm
precision = (4.0 * self.log_precision).tanh().exp() * 3.0"""
        pooling = """return (groups.transpose(1, 2) @ (slots * attention)).flatten(1)"""

    source = f"""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
{indent(init, "        ")}
        self.log_odds = nn.Parameter(torch.zeros(()))

    def pool(self, groups, slots, attention):
{indent(pooling, "        ")}

    def forward(self, x):
        groups, slots, signals = x.split((8, 8, 4), -1)
        dwell, rating, exposure, price = signals.unbind(-1)
{indent(dedent(keys).strip(), "        ")}
{indent(scoring, "        ")}

        # Integrate each visit's Gaussian utility density against the
        # probability that every rival falls below the integration point.
        gaps = (scores.amax(1, keepdim=True) - scores) * precision
        grid = torch.linspace(-5, 5, 21, dtype=x.dtype, device=x.device)
        z = gaps.unsqueeze(-1) + grid
        log_cdf = (0.5 * torch.erfc(-z / 2.0 ** 0.5)).log()
        rivals = log_cdf.sum(1, keepdim=True) - log_cdf
        attention = (rivals - 0.5 * z.square()).logsumexp(-1).softmax(1)
        mass = self.pool(groups, slots, attention)

        # Keep a weak, diffuse pointer in the background so distant visits
        # remain distinguishable when Gaussian probabilities round to zero.
        diffuse = self.pool(groups, slots, scores.softmax(1))
        count = mass.size(1)
        background = (1.0 - 1.0 / count) + diffuse
        odds = scores.size(1) * (4.0 * self.log_odds).clamp(-6, 6).exp()
        return (background + count * odds * mass).log()
"""
    return (
        ReviewedBlock(
            card="pointer",
            name=name,
            description=(
                description
                + " Learn bounded precision for Gaussian competition over visits. "
                "Pool repeated occurrences before mixing with a learned background "
                "that reserves one catalog cell's worth of mass for a broader "
                "softmax pointer and spreads the rest uniformly."
            ),
            source=source,
        ),
    )


# gh-copy-scatter motivates summing occurrences. The global background odds
# simplify the session-specific mixture in gh-repeat-gate.
BLOCKS = {
    # gh-attention-event-bias. Locally use the last group as a query.
    "discovery.gr.comeback": _pointer(
        "browse_alignment_tail_pointer",
        "Learn a direction over earlier dwell and agreement with the final "
        "group, scaled by the Bernoulli spread of a uniform group match. "
        "Exclude the query itself even if its item appeared earlier.",
        """
        query = groups[:, -1:]
        groups, slots = groups[:, :-1], slots[:, :-1]
        match = (groups * query).sum(-1)
        n = groups.size(-1)
        aligned = (n * match - 1.0) / (n - 1.0) ** 0.5
        features = torch.stack((dwell[:, :-1], aligned), -1)
        """,
    ),
    # gh-activation-product. Locally cross two fields of the same visit.
    "discovery.gr.coupled-signals": _pointer(
        "bilinear_level_tail_pointer",
        "Learn a direction over signed dwell times satisfaction and their "
        "normalized sum. The interaction can reverse the slope of either "
        "signal while the shared main effect separates two highs from two lows.",
        """
        product = dwell * rating
        level = (dwell + rating) / 2.0 ** 0.5
        features = torch.stack((product, level), -1)
        """,
    ),
    # gh-markov-lags. Locally use one observed lag without a user offset.
    "discovery.gr.follow-through": _pointer(
        "destination_tail_pointer",
        "Restrict the pointer to destinations of observed transitions. "
        "Learn a direction over source dwell and destination satisfaction, "
        "then credit the destination item for the entire transition.",
        """
        groups, slots = groups[:, 1:], slots[:, 1:]
        features = torch.stack((dwell[:, :-1], rating[:, 1:]), -1)
        """,
    ),
    # gh-copy-scatter. Locally pool each coordinate independently.
    "discovery.gr.intent-blend": _pointer(
        "separate_intent_tail_pointer",
        "Fit independent temperatures to satisfaction for groups and dwell "
        "for slots. Sum each pointer within its own marginal and multiply "
        "the marginals, allowing unseen pairs without separate item weights.",
        dual=True,
    ),
    # gh-attention-event-bias. Locally subtract exposure from dwell.
    "discovery.gr.organic-click": _pointer(
        "placement_contrast_tail_pointer",
        "Learn a direction over satisfaction and the normalized difference "
        "between dwell and exposure. Tie dwell and placement effects with "
        "opposite signs to discount attention driven by visibility.",
        """
        contrast = (dwell - exposure) / 2.0 ** 0.5
        features = torch.stack((contrast, rating), -1)
        """,
    ),
    # gh-two-distances inspires a local absolute price distance penalty.
    "discovery.gr.price-fit": _pointer(
        "price_proximity_tail_pointer",
        "Learn a direction over dwell and proximity to the basket center. "
        "A half-normal reference puts absolute price on the scale of dwell "
        "while keeping one slope for both sides of the basket.",
        """
        mean = (2.0 / torch.pi) ** 0.5
        proximity = (mean - price.abs()) / (1.0 - mean ** 2) ** 0.5
        features = torch.stack((dwell, proximity), -1)
        """,
    ),
    # gh-request-age. Locally use ordinal age in place of elapsed time.
    "discovery.gr.return-window": _pointer(
        "ordinal_age_tail_pointer",
        "Learn a direction over satisfaction and recency in units of the "
        "within-window position spread. Score each event before pooling "
        "so an old favorite keeps its own satisfaction and age.",
        """
        age = torch.arange(x.size(1), dtype=x.dtype, device=x.device).flip(0)
        recency = (age.mean() - age) / age.std(unbiased=False)
        features = torch.stack((rating, recency.expand_as(rating)), -1)
        """,
    ),
}
