"""Opt-in discovery masking for the frozen Gaussian visit pointers.

RepeatNet's gh-explore-mask excludes seen items from the discovery distribution.
Here the exclusion set is the structural support of the original pointer. For
two heads this includes every reachable combination of the two marginals.
"""

from ..ranked_blocks.gr import BLOCKS
from ..reserve import ReviewedBlock

_ATTENTION = "        attention = log_density.logsumexp(-1).softmax(1)\n"

_POOL = """        log_attention = log_density.logsumexp(-1).log_softmax(1)

        def pool(addresses, weights):
            # A rare visit can be reachable even when exp(weights) rounds to zero.
            hit = addresses.bool()
            present = hit.any(1)
            # Leave empty columns unmasked to avoid all -inf in logsumexp.
            # Their placeholder values are discarded by the final selection.
            exclude = present.unsqueeze(1) & ~hit
            return weights.masked_fill(exclude, -torch.inf).logsumexp(1), present

"""

_JOINT = """        items = (groups.unsqueeze(-1) * slots.unsqueeze(-2)).flatten(2)
        log_mass, support = pool(items, log_attention)
"""

_DUAL = """        category, has_group = pool(groups, log_attention[..., :1])
        variant, has_slot = pool(slots, log_attention[..., 1:])
        log_mass = (category.unsqueeze(2) + variant.unsqueeze(1)).flatten(1)
        support = (has_group.unsqueeze(2) & has_slot.unsqueeze(1)).flatten(1)
"""

_MASK = """
        # The outer log-softmax normalizes copy odds against one unit of
        # discovery mass. If either support is empty, only the other remains.
        odds = self.readout.bias.pow(4).mean() * log_attention.size(1)
        log_odds = odds.clamp_min(torch.finfo(x.dtype).tiny).log()
        count = (~support).sum(1, keepdim=True).to(x.dtype)
        return torch.where(support, log_mass + log_odds, -count.clamp_min(1).log())
"""


def block(task_id: str) -> ReviewedBlock:
    """Reuse the reviewed pointer up to the final Gaussian integration."""
    if task_id not in BLOCKS:
        raise ValueError("Unknown GR task")
    (base,) = BLOCKS[task_id]
    prefix, marker, tail = base.source.partition(_ATTENTION)
    if not marker:
        raise ValueError("Expected a ranked Gaussian pointer")
    if tail.startswith(
        "        mass = torch.bmm(groups.transpose(1, 2), slots * attention)"
    ):
        pooling = _JOINT
        summary = "Sum Gaussian attention by item in log space."
        support = "the group and slot pairs in eligible visits"
    elif tail.startswith(
        "        category = torch.bmm(groups.transpose(1, 2), attention[..., :1])"
    ):
        pooling = _DUAL
        summary = "Sum attention by marginal and multiply the marginals in log space."
        support = "all combinations of the observed groups and slots"
    else:
        raise ValueError("Unrecognized ranked pointer pooling")
    return ReviewedBlock(
        card=base.card,
        name=base.name + "_masked_discovery",
        description=(
            base.description.rsplit(". ", 1)[0]
            + f". {summary} Keep the learned copy odds. Locally adapt gh-explore-mask "
            f"by spreading discovery mass uniformly outside {support}."
        ),
        source=prefix + _POOL + pooling + _MASK,
    )
