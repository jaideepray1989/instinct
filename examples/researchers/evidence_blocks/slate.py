"""Small shared slate scorers for paired query and item coordinates.

A name identifies a mechanism record. The card covers set pooling or a
multiplicative cross. All scales, constrained parameterizations, secondary
channels and initialization choices below are local hypotheses. In particular,
the two DCN blocks use structured square matrices for the two fields.
"""

from .dnn import _block

BLOCKS = (
    _block(
        "deepsets",
        "ds-prototype-loo",
        "Favor items near the centroid of the other rows. Learn a diagonal "
        "embedding and a nonnegative squared-distance penalty.",
        """
        z = item * (0.1 * self.metric.tanh()).exp()
        prototype = (z.sum(1, keepdim=True) - z) / (z.size(1) - 1)
        features = -2.0 * (z - prototype).square().sum(-1, keepdim=True)
        """,
        (1.0,),
        init="self.metric = nn.Parameter(torch.zeros(4))",
        monotone=True,
    ),
    _block(
        "deepsets",
        "ds-deepset-center",
        "Favor large deviations from the slate mean. At a given squared "
        "radius, learn whether a broad departure matters more than one spike.",
        """
        delta = item - item.mean(1, keepdim=True)
        radius2 = delta.square().sum(-1)
        breadth = delta.abs().sum(-1) - 1.5 * radius2.clamp_min(1e-12).sqrt()
        features = torch.stack((radius2, breadth), -1)
        """,
        (1.0, 0.0),
    ),
    _block(
        "deepsets",
        "ds-deepset-exclusive",
        "Compare each attribute with its strongest rival, excluding self. "
        "Learn separate slopes for catching up and leading, and a weight "
        "for mean quality relative to the other items.",
        """
        rivals = (item.sum(1, keepdim=True) - item) / (item.size(1) - 1)
        quality = (item - rivals).mean(-1)
        best, second = item.topk(2, dim=1).values.split(1, dim=1)
        reference = torch.where(item == best, second, best)
        lead = (item - reference).amax(-1)
        features = 4.0 * torch.stack((lead.clamp_max(0), lead.relu(), quality), -1)
        """,
        (0.75, 1.0, 0.5),
    ),
    _block(
        "deepsets",
        "ds-order-bottleneck",
        "Penalize the worst rectified requirement violation with positive "
        "learned axis weights. Learn a reward for clearing every requirement "
        "and a tie breaker based on quality relative to the slate.",
        """
        deficit = query - item
        importance = (0.15 * self.axes.tanh()).exp()
        worst = (deficit.relu() * importance).amax(-1)
        slack = (-deficit.amax(-1)).relu()
        quality = (item - item.mean(1, keepdim=True)).mean(-1)
        features = 4.0 * torch.stack((-worst, slack, quality), -1)
        """,
        (1.0, 0.25, 0.0),
        init="self.axes = nn.Parameter(torch.zeros(4))",
    ),
    _block(
        "dcn",
        "ds-taste-mnl",
        "Start with a signed query-item dot product. A shared nonlinear "
        "coefficient model can emphasize or damp large query magnitudes "
        "while preserving each preference sign.",
        """
        strength = (query.square() - 1).tanh()
        taste = query * (0.25 * self.curvature.tanh() * strength).exp()
        features = 3.0 * (taste * item).sum(-1, keepdim=True)
        """,
        (1.0,),
        init="self.curvature = nn.Parameter(torch.zeros(()))",
        monotone=True,
    ),
    _block(
        "dcn",
        "dx-cross-offdiag",
        "Cross the two fields with zero within-field blocks and shared "
        "diagonal interaction weights in both directions. Learn how much "
        "the remaining matches support the strongest signed match.",
        """
        # W = [[0, D], [D, 0]] with learned diagonal D and tied biases.
        diagonal = (0.1 * self.axes.tanh()).exp()
        swapped = torch.cat((diagonal * item, diagonal * query), -1)
        h = x + x * (swapped + 0.1 * self.bias)
        left, right = (h - x).chunk(2, -1)
        match = 0.5 * (left + right)
        peak = match.amax(-1)
        rest = (match.sum(-1) - peak) / (match.size(-1) - 1)
        features = 3.0 * torch.stack((peak, rest), -1)
        """,
        (1.0, 0.0),
        init="""
        self.axes = nn.Parameter(torch.zeros(4))
        self.bias = nn.Parameter(torch.zeros(()))
        """,
    ),
    _block(
        "dcn",
        "dx-cross-matrix",
        "Penalize symmetric mismatch through a structured square matrix "
        "cross. Start with squared distance and learn axis importance and "
        "the additional cost of errors pointing in the same direction.",
        """
        # W = [[A, -A], [-A, A]], b = 0. The bounded rank-one term
        # cannot cancel the smallest positive diagonal of A.
        gap = query - item
        axis = (0.15 * self.axes.tanh()).exp()
        coupled = 0.25 * self.coupling.tanh() * gap.mean(-1, keepdim=True)
        projected = axis * gap + coupled
        h = x + x * torch.cat((projected, -projected), -1)
        features = -2.0 * (h - x).sum(-1, keepdim=True)
        """,
        (1.0,),
        init="""
        self.axes = nn.Parameter(torch.zeros(4))
        self.coupling = nn.Parameter(torch.zeros(()))
        """,
        monotone=True,
    ),
)
