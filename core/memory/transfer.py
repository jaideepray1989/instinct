"""Retrieve relevant contrasts with preference for unrepresented mechanisms."""

from ..search import BM25
from .coverage import mechanisms


def retrieve(question, family, profile, papers, observations, *, excluded=()):
    """Return paper evidence, measured analogies and contrary results separately.

    observations must already be filtered by target, study, exposure and time.
    Similar wording helps retrieval only. Applicability is judged at generation.
    """
    used = set(profile["counts"]) | set(profile["attempted"])
    blocked = set(excluded)
    sources = {}
    for card in papers:
        if card["arxiv"] in blocked:
            continue
        key = card["arxiv"]
        if key not in sources or card["family"] == family:
            sources[key] = dict(card, kind="paper", text=card["insight"])
    for obs in observations:
        if obs["outcome"] in {"win", "regression"}:
            sources[obs["ids"][0]] = dict(
                obs, kind=obs["outcome"], text=obs["hypothesis"]
            )
    if not sources:
        return {}
    rel = BM25(
        {k: v["text"] + " " + v.get("question", "") for k, v in sources.items()}
    ).score(question)
    options = []
    for key, s in sources.items():
        tags = set(mechanisms(s["text"]))
        new = sorted(tags - used)
        cross = s["family"] != family
        if cross and not rel[key]:
            continue
        # An adverse result for a shared assumption is worth retrieving too.
        target = bool(tags & used) if s["kind"] == "regression" else bool(new)
        score = rel[key] + 0.4 * int(target) + 0.2 * int(not cross)
        options.append((-score, key, dict(s, uncovered=new, cross_family=cross)))
    out = {}
    seen = set()
    for label, kind, cross in (
        ("L1", "paper", False),
        ("L2", "paper", True),
        ("D1", "win", False),
        ("D2", "regression", False),
        ("D3", "win", True),
    ):
        for _, key, row in sorted(options):
            unit = row.get("dataset", key)
            if (
                row["kind"] == kind
                and row["cross_family"] == cross
                and unit not in seen
            ):
                seen.add(unit)
                out[label] = row
                break
    return out
