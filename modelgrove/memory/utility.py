"""Evaluate marginal coverage after proposals have been frozen."""


def utility(original_hits, reserve_hit):
    """Use None for an unused slot. A duplicate hit adds no marginal coverage."""
    if len(original_hits) != 5 or not all(type(x) is bool for x in original_hits):
        raise ValueError("Expected five judgments")
    if reserve_hit is not None and type(reserve_hit) is not bool:
        raise ValueError("Expected a reserve judgment or None")
    covered = any(original_hits)
    return dict(
        win1=original_hits[0],
        win5=covered,
        appended=reserve_hit is not None,
        redundant=covered and bool(reserve_hit),
        recovered=not covered and bool(reserve_hit),
        expanded=covered or bool(reserve_hit),
    )
