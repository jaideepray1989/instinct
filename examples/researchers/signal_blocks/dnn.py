"""Local slate-ranking hypotheses. The IDs below refer to mechanisms.json."""

from textwrap import dedent, indent

from ..reserve import ReviewedBlock


def _source(body, channels=1):
    """Give each statistic its own weights on a common range of initial slopes.

    The linear path preserves large gaps. The tanh path can refine small ones.
    Centering removes common offsets before this nonlinear transformation.
    """
    return f"""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.adjust = nn.Parameter(torch.zeros(()))
        self.slopes = nn.Parameter(torch.linspace(0.25, 1.25, 32))
        self.readout = nn.Linear({32 * channels}, 1, bias=False)
        nn.init.zeros_(self.readout.weight)

    def forward(self, x):
        gain = self.adjust.tanh()
{indent(dedent(body).strip(), "        ")}
        contrast = features - features.mean(1, keepdim=True)
        h = contrast.unsqueeze(-1) * self.slopes
        return self.readout((h + h.tanh()).flatten(-2)).squeeze(-1)
"""


BLOCKS = {
    # ds-deepset-center, ds-relation-row. Local hypothesis: nearby peers
    # can refine the global notion of a representative item.
    "discovery.dnn.catalog-center": (
        ReviewedBlock(
            card="deepsets",
            name="consensus_with_peer_density",
            description=(
                "Measure squared distance from the slate mean. Pool inverse "
                "distances to peers and learn a bounded adjustment for items "
                "in dense neighborhoods. Omit individual preferences."
            ),
            source=_source("""
                items = x[..., 4:]
                delta = items - items.mean(1, keepdim=True)
                radius = delta.square().mean(-1, keepdim=True)
                pairs = items.unsqueeze(2) - items.unsqueeze(1)
                density = (1 + pairs.square().mean(-1)).reciprocal()
                support = density.mean(-1, keepdim=True)
                features = radius + gain * support
            """),
        ),
    ),
    # dx-cross-matrix, dx-mask-residual. Local hypothesis: very large signed
    # products may have a different marginal value from smaller matches.
    "discovery.dnn.compatibility": (
        ReviewedBlock(
            card="dcn",
            name="preference_normalized_signed_cross",
            description=(
                "Cross corresponding signed preferences and attributes. Learn "
                "a bounded adjustment to each product using its hyperbolic "
                "tangent. Divide the sum by the query norm to share a scale "
                "across users without changing the order within a query."
            ),
            source=_source("""
                query, items = x.chunk(2, -1)
                match = query * items
                adjusted = match + gain * match.tanh()
                norm = query.square().sum(-1, keepdim=True).clamp_min(1e-6).sqrt()
                features = adjusted.sum(-1, keepdim=True) / norm
            """),
        ),
    ),
    # ds-deepset-center, ds-spread-taste. Local hypothesis: measure dispersion
    # along each item's direction so the comparison also captures correlations.
    "discovery.dnn.distinctiveness": (
        ReviewedBlock(
            card="deepsets",
            name="directional_slate_spread",
            description=(
                "Center item vectors and pool the squared projections onto each "
                "item's direction. Contrast this directional spread with the "
                "slate's overall variance. Learn how it scales squared radius."
            ),
            source=_source("""
                items = x[..., 4:]
                delta = items - items.mean(1, keepdim=True)
                radius = delta.square().sum(-1, keepdim=True)
                direction = delta / radius.clamp_min(1e-6).sqrt()
                projection = direction @ delta.transpose(1, 2)
                spread = projection.square().mean(-1, keepdim=True)
                typical = delta.square().mean((1, 2), keepdim=True)
                relative = (spread - typical) / (spread + typical).clamp_min(1e-6)
                features = radius * (1 + gain * relative) / (delta.size(-1) ** 0.5)
            """),
        ),
    ),
    # ds-group-anchor, ds-deepset-center. Local hypothesis: a lead may
    # matter differently from a shortfall, independently of average quality.
    "discovery.dnn.scarcity": (
        ReviewedBlock(
            card="deepsets",
            name="asymmetric_lead_and_quality",
            description=(
                "Compare each attribute with the strongest other item, using "
                "the runner-up for leaders. Learn how strongly to count deficits "
                "when even the best margin is negative. Score the margin and "
                "mean quality separately after centering across the slate."
            ),
            source=_source(
                """
                items = x[..., 4:]
                best, second = items.topk(2, dim=1).values.split(1, dim=1)
                rival = torch.where(items == best, second, best)
                margin = (items - rival).amax(-1, keepdim=True)
                adjusted = margin + gain * (-margin).relu()
                quality = items.mean(-1, keepdim=True)
                features = torch.cat((adjusted, quality), -1)
                """,
                channels=2,
            ),
        ),
    ),
    # dx-cross-matrix, ds-pna-reducers. Local hypothesis: let background
    # agreement adjust a peak on a common per-query scale.
    "discovery.dnn.specialist": (
        ReviewedBlock(
            card="dcn",
            name="query_scaled_peak_contrast",
            description=(
                "Cross each signed preference with the matching attribute. "
                "Learn how much the average of the other matches adjusts the "
                "peak. Normalize by query root mean square before comparing "
                "alternatives."
            ),
            source=_source("""
                query, items = x.chunk(2, -1)
                match = query * items
                peak = match.amax(-1, keepdim=True)
                rest = (match.sum(-1, keepdim=True) - peak) / (match.size(-1) - 1)
                scale = query.square().mean(-1, keepdim=True).clamp_min(1e-6).sqrt()
                features = (peak + gain * rest) / scale
            """),
        ),
    ),
    # dx-cross-scalar, dx-mask-residual. Local hypothesis: compare each
    # mismatch with its own RMS scale to detect concentrated errors.
    "discovery.dnn.substitutes": (
        ReviewedBlock(
            card="dcn",
            name="relative_mismatch_cross",
            description=(
                "Cross absolute errors with their relative deviation from "
                "the item's root mean square error. Learn a bounded adjustment "
                "from additive distance toward or away from a cost that "
                "emphasizes large misses. Both signs have equal cost."
            ),
            source=_source("""
                query, items = x.chunk(2, -1)
                error = (items - query).abs()
                rms = error.square().mean(-1, keepdim=True).clamp_min(1e-8).sqrt()
                relative = error / rms - 1
                cost = error * (1 + gain * relative)
                features = cost.sum(-1, keepdim=True) / (error.size(-1) ** 0.5)
            """),
        ),
    ),
    # ds-order-bottleneck, ds-deepset-sum. Local hypothesis: pool secondary
    # deficits separately so surplus elsewhere cannot cancel a shortfall.
    "discovery.dnn.veto": (
        ReviewedBlock(
            card="deepsets",
            name="secondary_shortfall_pool",
            description=(
                "Keep the minimum signed slack so fully feasible items remain "
                "distinguishable. Sum rectified deficits, remove the worst "
                "once, and learn a bounded contribution from the remaining "
                "average shortfall."
            ),
            source=_source("""
                query, items = x.chunk(2, -1)
                slack = items - query
                floor = slack.amin(-1, keepdim=True)
                total = (-slack).relu().sum(-1, keepdim=True)
                rest = (total - (-floor).relu()) / (slack.size(-1) - 1)
                features = floor + gain * rest
            """),
        ),
    ),
}
