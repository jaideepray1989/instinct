"""Visit pointers with separate controls for direction and uncertainty.

The paper supplies position attention. The signals, direction priors, noise
models and scales below are local hypotheses. No catalog IDs are learned.
"""

from textwrap import dedent, indent

from ..reserve import ReviewedBlock

# Each entry defines two reference axes and an optional third axis. Give the
# first two approximately unit spread, independent of the current session.
_AXES = {
    # gh-attention-event-bias. Use the last group as a categorical query.
    "comeback": (
        "earlier dwell and standardized agreement with the final group",
        "a change in the dwell slope for matching groups",
        """
        query = groups[:, -1:]
        groups, slots = groups[:, :-1], slots[:, :-1]
        same = (groups * query).sum(-1)
        n = groups.size(-1)
        primary = dwell[:, :-1]
        secondary = (n * same - 1.0) / (n - 1.0) ** 0.5
        """,
        "primary * secondary",
    ),
    # gh-activation-product. Use the cross term within one visit.
    "coupled-signals": (
        "signed dwell times satisfaction and their normalized sum",
        "a signed dwell versus satisfaction contrast",
        """
        primary = dwell * rating
        secondary = (dwell + rating) / 2.0 ** 0.5
        """,
        "(dwell - rating) / 2.0 ** 0.5",
    ),
    # gh-markov-lags. Use the observed edge to address its destination.
    "follow-through": (
        "predecessor dwell and destination satisfaction on observed transitions",
        "agreement between source dwell and destination satisfaction",
        """
        groups, slots = groups[:, 1:], slots[:, 1:]
        primary = dwell[:, :-1]
        secondary = rating[:, 1:]
        """,
        "primary * secondary",
    ),
    # gh-attention-event-bias. Contrast exposure with dwell before pooling.
    "organic-click": (
        "the standardized dwell minus exposure contrast and satisfaction",
        "a common dwell and exposure term that loosens the equal subtraction",
        """
        primary = (dwell - exposure) / 2.0 ** 0.5
        secondary = rating
        """,
        "(dwell + exposure) / 2.0 ** 0.5",
    ),
    # gh-two-distances. Use distance to the public basket reference.
    "price-fit": (
        "dwell and symmetric basket proximity on a half-normal reference scale",
        "a change in the value of dwell with proximity",
        """
        center = (2.0 / torch.pi) ** 0.5
        primary = dwell
        secondary = (center - price.abs()) / (1.0 - center ** 2) ** 0.5
        """,
        "primary * secondary",
    ),
    # gh-request-age. Substitute the ordinal gap from the last visit.
    "return-window": (
        "satisfaction and standardized chronological position",
        "a change in the satisfaction slope with recency",
        """
        time = torch.linspace(-1, 1, x.size(1), dtype=x.dtype, device=x.device)
        primary = rating
        secondary = (time / time.square().mean().sqrt()).expand_as(primary)
        """,
        "primary * secondary",
    ),
}


def _direction(task, context, strength):
    # gh-copy-scatter motivates adding probability for repeated addresses.
    if task == "intent-blend":
        # Each axis has one signal, so learn the two precisions directly.
        init = """self.readout = nn.Linear(1, 2, bias=False)
nn.init.zeros_(self.readout.weight)"""
        score = """signals = torch.stack((rating, dwell), -1)
focus = self.readout.weight[:, 0]"""
        description = (
            "Learn independent precisions on satisfaction for groups and dwell "
            "for slots. Multiply the pooled marginals to allow unseen pairs."
        )
        if context:
            init += "\nself.cross = nn.Parameter(torch.zeros(2))"
            score += f"""
loading = {strength} * (4.0 * self.cross).tanh()
scores = (signals + loading * signals.flip(-1)) / (1.0 + loading.square()).sqrt()"""
            description += (
                " Each signal can enter the opposite head with a signed "
                f"coefficient bounded by {strength}."
            )
        else:
            score += "\nscores = signals"
        pool = """category = groups.transpose(1, 2) @ attention[..., :1]
variant = attention[..., 1:].transpose(1, 2) @ slots
mass = (category * variant).flatten(1)"""
        return init, score, pool, description

    axes, extra, features, modifier = _AXES[task]
    init = """self.readout = nn.Linear(1, 1, bias=False)
nn.init.zeros_(self.readout.weight)
self.focus = nn.Parameter(torch.zeros(()))"""
    # An angle removes the flat radial degree of freedom in a normalized
    # two-weight projection. Rotating either way can reverse a signal.
    score = (
        dedent(features).strip()
        + f"""
angle = torch.pi / 8 + {4.0 + strength * 4.0} * self.readout.weight
utility = angle.cos() * primary + angle.sin() * secondary"""
    )
    description = (
        f"Learn a direction and precision over {axes}. "
        "Start with more weight on the first signal."
    )
    if context:
        init += "\nself.adjust = nn.Parameter(torch.zeros(()))"
        score += f"""
extra = {modifier}
loading = {strength} * (4.0 * self.adjust).tanh()
utility = (utility + loading * extra) / (1.0 + loading.square()).sqrt()"""
        description += f" Allow {extra} with absolute weight up to {strength}."
    score += "\nscores = utility.unsqueeze(-1)\nfocus = self.focus"
    pool = "mass = (groups.transpose(1, 2) @ (slots * attention)).flatten(1)"
    return init, score, pool, description


# gh-repeat-gate inspires a global copy / discovery mixture. A second, bounded
# mixture within the pointer lets heavier tails contribute to repeat scoring.
_STRENGTH = {"tight": 0.0625, "balanced": 0.25, "flexible": 0.5}


def block(task_id, hypothesis, regime):
    """Emit one standalone position pointer for direct composition."""
    task = task_id.removeprefix("discovery.gr.")
    if task_id != "discovery.gr." + task or (
        task != "intent-blend" and task not in _AXES
    ):
        raise ValueError("Unknown GR task")
    if hypothesis not in ("core", "context") or regime not in _STRENGTH:
        raise ValueError("Unknown pointer hypothesis or regime")
    strength = _STRENGTH[regime]
    init, score, pool, description = _direction(task, hypothesis == "context", strength)
    source = f"""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
{indent(init, "        ")}
        self.tail = nn.Parameter(torch.zeros(()))
        self.background = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        groups, slots, signals = x.split((8, 8, 4), -1)
        dwell, rating, exposure, price = signals.unbind(-1)
{indent(score, "        ")}

        # Cross-session scale is informative. Estimate precision independently
        # of direction and keep the rival CDFs in a safe numerical range.
        precision = 3.0 * (1.5 * (4.0 * focus).tanh()).exp()
        gaps = (scores.amax(1, keepdim=True) - scores) * precision
        grid = torch.linspace(-5, 5, 21, dtype=x.dtype, device=x.device)
        z = gaps.clamp_max(20.0).unsqueeze(-1) + grid
        cdf = 0.5 * torch.erfc(-z / 2.0 ** 0.5)
        log_cdf = cdf.clamp_min(1e-8).log()
        rivals = log_cdf.sum(1, keepdim=True) - log_cdf
        gaussian = (rivals - 0.5 * z.square()).logsumexp(-1).softmax(1)

        # Mix winner probabilities before merging repeated addresses.
        # Match the two noise variances and retain a broad fallback for
        # near-zero probabilities when the leading visit is far ahead.
        heavy = (-gaps * (torch.pi / 6.0 ** 0.5)).softmax(1)
        share = {strength} * (4.0 * self.tail - 1.0).sigmoid()
        pointer = gaussian + share * (heavy - gaussian)
        attention = pointer + (scores.softmax(1) - pointer) * 0.0001
{indent(pool, "        ")}

        odds = scores.size(1) * (6.0 * self.background).clamp(-6, 6).exp()
        return torch.log1p(mass * mass.size(1) * odds)
"""
    return ReviewedBlock(
        card="pointer",
        name=f"{task.replace('-', '_')}_{hypothesis}_{regime}_race",
        description=(
            description
            + f" The {regime} model learns a softmax share up to {strength:.2%} "
            "alongside Gaussian competition, with a weak diffuse fallback. "
            "Sum repeated probabilities and learn a uniform catalog floor."
        ),
        source=source,
    )
