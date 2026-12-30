"""Trainable slate operators keyed by evidence ID, independent of task names.

Each item shares the same scorer. The first four coordinates are query fields,
the last four are item fields. Direct models start with the stated local prior.
All paths reach the final readout so that zeroing it preserves a residual parent.
"""

from textwrap import dedent, indent

from ..reserve import ReviewedBlock


def _block(card, name, description, features, weights, *, init="", monotone=False):
    output = "self.readout(features)"
    if monotone:
        # For a distance penalty use a nonnegative slope. Pick the right
        # derivative at zero so a zero-start residual can still be trained.
        output = "nn.functional.linear(features, torch.where(w >= 0, w, -w))"
        features = dedent(features).strip() + "\nw = self.readout.weight"
    source = f"""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
{indent(dedent(init).strip(), "        ")}
        self.readout = nn.Linear({len(weights)}, 1, bias=False)
        with torch.no_grad():
            self.readout.weight.copy_(torch.tensor([{weights!r}]))

    def forward(self, x):
        query, item = x.chunk(2, -1)
{indent(dedent(features).strip(), "        ")}
        return {output}.squeeze(-1)
"""
    return ReviewedBlock(card=card, name=name, description=description, source=source)


# Both choices use the same DCN cross layer. Only the starting matrix and
# readout differ. These priors are local hypotheses, not claims from DCN.
def _cross(description, readout, init):
    return _block(
        "dcn",
        "dx-cross-matrix",
        description,
        """
        h = x + x * self.cross(x)
        features = (h - x).sum(-1, keepdim=True)
        """,
        (readout,),
        init=init,
    )


CROSS_INITIALIZERS = {
    "dx-cross-matrix": {
        "distance": _cross(
            "Initialize a full cross matrix with opposite signs for paired fields "
            "so its interaction terms sum to a squared distance. Learn how much "
            "to penalize mismatches and whether to mix axes.",
            -0.5,
            """
            self.cross = nn.Linear(8, 8)
            with torch.no_grad():
                difference = torch.cat((torch.eye(4), -torch.eye(4)), 1)
                self.cross.weight.copy_(difference.T @ difference)
                self.cross.bias.zero_()
            """,
        ),
        "alignment": _cross(
            "Start with a query-item dot product, with no item norm penalty. "
            "Learn the full cross matrix to mix axes and adjust each match.",
            1.0,
            """
            self.cross = nn.Linear(8, 8)
            with torch.no_grad():
                self.cross.weight.copy_(0.5 * torch.eye(8).roll(4, 1))
                self.cross.bias.zero_()
            """,
        ),
    }
}


BLOCKS = (
    _block(
        "deepsets",
        "ds-prototype-loo",
        "Learn a diagonal metric and rank by decreasing squared distance to "
        "the prototype of the other items. Start with equal axis scales.",
        """
        z = item * (0.25 * self.scale.tanh()).exp()
        prototype = (z.sum(1, keepdim=True) - z) / (z.size(1) - 1)
        features = -(z - prototype).square().sum(-1, keepdim=True)
        """,
        (0.5,),
        init="self.scale = nn.Parameter(torch.zeros(4))",
        monotone=True,
    ),
    _block(
        "deepsets",
        "ds-relation-row",
        "Score each focal item against all peers. Learn to trade mean "
        "squared distance against neighborhood support at a learned radius.",
        """
        gap = item.unsqueeze(2) - item.unsqueeze(1)
        distance = gap.square().mean(-1)
        support = (1 + distance * self.precision.exp()).reciprocal()
        relations = torch.stack((distance, support), dim=-1)
        features = relations.mean(2)
        """,
        (-2.0, 0.25),
        init="self.precision = nn.Parameter(torch.zeros(()))",
    ),
    _block(
        "deepsets",
        "ds-deepset-center",
        "Score deviations from the mean using a shared combination of "
        "squared and absolute distances. Start by favoring outliers.",
        """
        centered = item - item.mean(1, keepdim=True)
        radius = centered.square().sum(-1)
        breadth = centered.abs().sum(-1)
        features = torch.stack((radius, breadth), -1)
        """,
        (0.5, 0.0),
    ),
    _block(
        "deepsets",
        "ds-deepset-exclusive",
        "Compare each item with its rivals' mean quality and their strongest "
        "attribute values. Learn the relative value of its best lead.",
        """
        rival_mean = (item.sum(1, keepdim=True) - item) / (item.size(1) - 1)
        top, second = item.topk(2, dim=1).values.split(1, dim=1)
        rival_best = torch.where(item == top, second, top)
        edge = (item - rival_best).amax(-1)
        quality = (item - rival_mean).tanh().mean(-1)
        features = torch.stack((edge, quality), -1)
        """,
        (1.0, 0.5),
    ),
    _block(
        "deepsets",
        "ds-order-shortfall",
        "Penalize squared requirement shortfalls. Learn a smaller preference "
        "for above-average supply to distinguish feasible alternatives.",
        """
        violation = (query - item).relu().square().sum(-1)
        quality = (item - item.mean(1, keepdim=True)).tanh().mean(-1)
        features = torch.stack((-violation, quality), -1)
        """,
        (0.5, 0.1),
    ),
    _block(
        "deepsets",
        "ds-order-bottleneck",
        "Start with the worst violation and learn positive axis importances. "
        "Use average shortfall relative to the slate as secondary evidence.",
        """
        deficit = (query - item).relu()
        weighted = deficit * (0.25 * self.importance.tanh()).exp()
        worst = weighted.amax(-1)
        relative = (deficit - deficit.mean(1, keepdim=True)).tanh().mean(-1)
        features = torch.stack((-worst, -relative), -1)
        """,
        (1.0, 0.1),
        init="self.importance = nn.Parameter(torch.zeros(4))",
    ),
    _block(
        "deepsets",
        "ds-pna-flat",
        "Compare squared deviations in raw and standardized units. Floor "
        "axis dispersion to keep nearly constant attributes from dominating.",
        """
        delta = item - item.mean(1, keepdim=True)
        scale = delta.square().mean(1, keepdim=True).clamp_min(0.04).sqrt()
        standardized = (delta / scale).square().sum(-1)
        raw = delta.square().sum(-1)
        features = torch.stack((standardized, raw), -1)
        """,
        (0.25, 0.25),
    ),
    _block(
        "dcn",
        "ds-scan-lse",
        "Map each scalar pair to vectors (query, scale, 0) and (item, 0, scale). "
        "Pool their cosine matches with a learned smooth maximum. A large "
        "initial scale limits saturation of the signed products.",
        """
        scale2 = 16.0 * self.log_scale2.exp()
        cross = query * item
        norms = ((query.square() + scale2) * (item.square() + scale2)).sqrt()
        cosine = cross / norms
        sharpness = 64.0 * self.log_sharpness.exp()
        pooled = torch.logsumexp(sharpness * cosine, -1, keepdim=True)
        features = scale2 * pooled / sharpness
        """,
        (1.0,),
        init="""
        self.log_scale2 = nn.Parameter(torch.zeros(()))
        self.log_sharpness = nn.Parameter(torch.zeros(()))
        """,
    ),
    _block(
        "dcn",
        "ds-taste-mnl",
        "Initialize each taste coefficient at the corresponding query value. "
        "Learn a shared nonlinear adjustment before crossing with the item.",
        """
        change = self.adjust(query.unsqueeze(-1)).squeeze(-1)
        taste = query + 0.25 * change
        features = (taste * item).sum(-1, keepdim=True)
        """,
        (1.0,),
        init="""
        self.adjust = nn.Sequential(nn.Linear(1, 8), nn.Tanh(), nn.Linear(8, 1))
        nn.init.zeros_(self.adjust[-1].weight)
        nn.init.zeros_(self.adjust[-1].bias)
        """,
    ),
    CROSS_INITIALIZERS["dx-cross-matrix"]["distance"],
    _block(
        "deepsets",
        "ds-edge-rank",
        "Learn the balance between isolation from the three nearest peers "
        "and distance to the slate mean. Start by emphasizing global distance.",
        """
        gap = item.unsqueeze(2) - item.unsqueeze(1)
        nearest = gap.square().sum(-1).topk(4, largest=False).values[..., 1:]
        local = nearest.clamp_min(1e-8).sqrt().mean(-1)
        global_distance = (item - item.mean(1, keepdim=True)).square().sum(-1)
        features = torch.stack((local, global_distance), -1)
        """,
        (0.25, 0.5),
    ),
)
