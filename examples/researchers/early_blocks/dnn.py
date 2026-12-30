"""Short-budget slate models. Mechanism IDs refer to mechanisms.json."""

from textwrap import dedent, indent

from ..reserve import ReviewedBlock

# Bounds on each auxiliary coefficient in the units of the features below.
_LIMITS = {"tight": 0.08, "balanced": 0.4, "flexible": 1.2}

# Each entry supplies the shared geometry and two competing local hypotheses.
# Auxiliary channels are contrasts where appropriate, so a change in their
# weights addresses more than calibration of the main score.
_MODELS = {
    # ds-deepset-center, ds-relation-row
    "discovery.dnn.catalog-center": (
        "deepsets",
        """
        item = x[..., 4:]
        delta = item - item.mean(1, keepdim=True)
        anchor = -0.5 * delta.square().sum(-1)
        """,
        {
            "core": (
                (
                    "Favor low squared radius around the slate mean. Learn how "
                    "much to penalize concentration of deviations on a single axis."
                ),
                """
                deviations = delta.abs()
                concentration = deviations.amax(-1) - deviations.mean(-1)
                """,
                ("-concentration",),
            ),
            "context": (
                (
                    "Favor low squared radius around the slate mean. Learn extra "
                    "support from nearby peers and a shift toward the coordinate median."
                ),
                """
                pair = item.unsqueeze(2) - item.unsqueeze(1)
                support = (1 + pair.square().mean(-1)).reciprocal().mean(-1)
                ordered = item.sort(1).values
                size = item.size(1)
                median = ordered[:, (size - 1) // 2 : size // 2 + 1].mean(1, keepdim=True)
                offset = median - item.mean(1, keepdim=True)
                shift = (delta * offset).sum(-1)
                """,
                ("4 * support", "shift"),
            ),
        },
    ),
    # dx-cross-matrix, dx-cross-context, dx-mask-residual
    "discovery.dnn.compatibility": (
        "dcn",
        """
        query, item = x.chunk(2, -1)
        product = query * item
        anchor = product.sum(-1)
        """,
        {
            "core": (
                (
                    "Sum signed matches. Learn a shared change in marginal value "
                    "as individual products saturate."
                ),
                """
                saturation = product.tanh() - 0.5 * product
                """,
                ("saturation.sum(-1)",),
            ),
            "context": (
                (
                    "Sum signed matches. Learn to emphasize stronger preferences "
                    "and adjust for alignment with the item direction alone."
                ),
                """
                strength = query.abs()
                relative = strength - strength.mean(-1, keepdim=True)
                emphasis = (relative.tanh() * product).sum(-1)
                length = item.square().sum(-1).clamp_min(1e-6).sqrt()
                alignment = anchor / length
                """,
                ("emphasis", "2 * alignment - anchor"),
            ),
        },
    ),
    # ds-deepset-center, ds-spread-taste, ds-relation-row
    "discovery.dnn.distinctiveness": (
        "deepsets",
        """
        item = x[..., 4:]
        delta = item - item.mean(1, keepdim=True)
        squared = delta.square()
        anchor = 0.5 * squared.sum(-1)
        """,
        {
            "core": (
                (
                    "Favor high squared radius. Learn the premium for an unusual "
                    "combination of moderate deviations over one extreme attribute."
                ),
                """
                breadth = delta.abs().sum(-1) - squared.sum(-1).sqrt()
                """,
                ("breadth",),
            ),
            "context": (
                (
                    "Favor high squared radius. Learn extra weight for deviations "
                    "on low-variance axes and isolation from the closest peer."
                ),
                """
                variance = squared.mean(1, keepdim=True)
                typical = variance.mean(-1, keepdim=True)
                rarity = (typical - variance) / (typical + variance).clamp_min(1e-6)
                unusual = (squared * rarity).sum(-1)
                pair = item.unsqueeze(2) - item.unsqueeze(1)
                nearest = pair.square().mean(-1).topk(2, largest=False).values[..., 1]
                """,
                ("unusual", "nearest"),
            ),
        },
    ),
    # ds-group-anchor, ds-deepset-center, ds-pna-reducers
    "discovery.dnn.scarcity": (
        "deepsets",
        """
        item = x[..., 4:]
        best, second = item.topk(2, dim=1).values.split(1, dim=1)
        rival = torch.where(item == best, second, best)
        gaps = item - rival
        lead = gaps.amax(-1)
        quality = item.mean(-1)
        anchor = lead + 0.5 * quality
        """,
        {
            "core": (
                (
                    "Combine the best signed gap against other items with half "
                    "the mean quality. Learn the quality weight separately."
                ),
                "",
                ("quality",),
            ),
            "context": (
                (
                    "Start with the best rival gap and half the mean quality. "
                    "Learn the quality weight and a distinct premium for positive leads."
                ),
                "",
                ("quality", "lead.relu()"),
            ),
        },
    ),
    # dx-cross-matrix, ds-pna-reducers
    "discovery.dnn.specialist": (
        "dcn",
        """
        query, item = x.chunk(2, -1)
        product = query * item
        peak = product.amax(-1)
        background = (product.sum(-1) - peak) / (product.size(-1) - 1)
        """,
        {
            "core": (
                (
                    "Favor the strongest signed match. Learn a separate coefficient "
                    "on the mean of the three other matches, starting at zero."
                ),
                """
                anchor = peak
                """,
                ("background",),
            ),
            "context": (
                (
                    "Favor the strongest signed match with modest support from "
                    "the other matches. Learn that support and an extra runner-up effect."
                ),
                """
                anchor = peak + 0.2 * background
                runner = product.topk(2, dim=-1).values[..., 1]
                """,
                ("background", "runner - background"),
            ),
        },
    ),
    # dx-cross-scalar, dx-cross-matrix, dx-mask-residual
    "discovery.dnn.substitutes": (
        "dcn",
        """
        query, item = x.chunk(2, -1)
        error = (item - query).abs()
        anchor = -error.sum(-1)
        """,
        {
            "core": (
                (
                    "Use negative absolute distance. Learn whether uneven errors "
                    "deserve extra cost at equal total mismatch."
                ),
                """
                centered = error - error.mean(-1, keepdim=True)
                dispersion = (centered * centered.tanh()).mean(-1)
                """,
                ("-dispersion",),
            ),
            "context": (
                (
                    "Use negative absolute distance. Learn a correction toward "
                    "quadratic cost and sensitivity to errors on stronger preferences."
                ),
                """
                curvature = error * (0.25 * error - 1)
                level = query.abs()
                importance = (level - level.mean(-1, keepdim=True)).tanh()
                weighted = (error * importance).sum(-1)
                """,
                ("-curvature.sum(-1)", "-weighted"),
            ),
        },
    ),
    # ds-order-bottleneck, ds-order-shortfall, ds-deepset-sum
    "discovery.dnn.veto": (
        "deepsets",
        """
        query, item = x.chunk(2, -1)
        slack = item - query
        weakest = slack.amin(-1)
        quality = slack.mean(-1)
        """,
        {
            "core": (
                (
                    "Score the worst signed margin. Learn a separate mean slack "
                    "weight to allow other attributes to compensate."
                ),
                """
                anchor = weakest
                """,
                ("quality",),
            ),
            "context": (
                (
                    "Combine worst margin with modest mean slack. Learn the slack "
                    "weight and a cost for additional unmet requirements."
                ),
                """
                anchor = weakest + 0.2 * quality
                deficit = (-slack).relu()
                others = deficit.sum(-1) - (-weakest).relu()
                """,
                ("quality", "-others / 3"),
            ),
        },
    ),
}


def block(task_id, hypothesis, regime):
    """Build a standalone, permutation-equivariant correction for direct use."""
    card, geometry, hypotheses = _MODELS[task_id]
    description, extra, channels = hypotheses[hypothesis]
    limit = _LIMITS[regime]
    body = dedent(geometry).strip() + "\n" + dedent(extra).strip()
    features = ", ".join(channels)
    # Start exactly at the signed anchor. A positive global scale can adapt
    # without changing order. Tanh bounds each rank-changing coefficient,
    # while its inner gain allows useful updates in a short optimizer run.
    source = f"""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.log_scale = nn.Parameter(torch.zeros(()))
        self.readout = nn.Linear({len(channels)}, 1, bias=False)
        nn.init.zeros_(self.readout.weight)

    def forward(self, x):
{indent(body.rstrip(), "        ")}
        features = torch.stack(({features},), dim=-1)
        features = features - features.mean(1, keepdim=True)
        anchor = anchor - anchor.mean(1, keepdim=True)
        weights = {limit} * (4 * self.readout.weight).tanh()
        adjustment = nn.functional.linear(features, weights).squeeze(-1)
        scale = (1.5 * (3 * self.log_scale).tanh()).exp()
        return scale * (anchor + adjustment)
"""
    task = task_id.rsplit(".", 1)[-1].replace("-", "_")
    return ReviewedBlock(
        card=card,
        name=f"early_{task}_{hypothesis}_{regime}",
        description=(
            f"{description} Each learned coefficient adjustment is bounded "
            f"by {limit} before a shared positive logit scale."
        ),
        source=source,
    )
