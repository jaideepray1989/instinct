"""Agent-side source review for memory-assisted architecture proposals."""

from hashlib import sha256

from core.memory.records import encode

from . import corrections, specialists

DESIGN_RULE = """Only the component in mechanisms[card] has paper support.
Treat branches as local adaptations and reflection prose as a suggestion.
Explain the proposed transfer as an untested hypothesis. Do not introduce
other operators, citations or reported gains. Abstain with {} if the
listed mechanisms cannot support the proposal."""

# SHA-256 of each reviewed, normalized paper record, including the source ID,
# full arXiv URL, title, scope, idea, limitation and suggested control. Pin
# individual records so new unrelated notes and trial history remain usable.
PAPERS = {
    "dcn": "f87c9b60fedcf242c0a7c405f9e1c111feb700fe7d4212eed7af5e729a3a3934",  # 2008.13535v2
    "deepsets": "41004ea69c6c676ee5d0634f38ee82600bde2a5b8af7a291659d6debe76e842e",  # 1703.06114v3
    "pointer": "5027585d5ba4b3f7fd0db84dd8c42fcc59eb7f5827f6bf41c0cbe21495299bcf",  # 1506.03134
    "gru4rec": "ccdc1bbf6406f72a0e1250c35f0dc9ff6b99d58f56120f2f9900d623915257a4",  # 1511.06939v4
    "pool": "c73fedaa285c019bb8e329ef27243ec1f8b6d57c1d8e396faf72a8ec5da739b2",  # 2004.05718
    "relations": "15597e0dc543680b7b040dfe2d8de579b78c923b4b5a123a9c8ec3fdc68d027c",  # 1706.01427
    "ngram": "bb158da3b4d61f7f520fd82cbe3cf545070f213fb16af269e62a9755788e8f23",  # 1408.5882
    "relative": "1b5d935c55a4dbc81daa7eede23adb6c804992a6edca665de19550fed77c4f82",  # 1901.02860
    "film": "6b7003ce3048de1414acce1d9c05ad80a649407d88ef8fb22cf14f0389ccc8f0",  # 1709.07871
    "fourier": "d5ed6b8157d1d515d10910fd3bca35b85c757682a573579929bfb20c5b30c906",  # 2006.10739
    "fedformer": "1d670e4cac48cd673cc14355dd6c012ad94b0c85f11e735fc2473bb8985793df",  # 2201.12740v3
    "resnet": "5cf5048f1e13066eab7e760a535af42a2e19096c3540fcd086d5525f517c4e54",  # 1512.03385v1
    "channel": "1e0d7a8562ebbbe8a0fb2bff03fb2e15e90388db0644ac84d58c691bcd4bf61f",  # 1709.01507
    "partial": "46d85d55fa8385a629a6987340fc5fab4a43d8c975a76301d6cfd98c52ab2703",  # 1804.07723
}

# Keep attribution narrow. The paper supports this component alone.
MECHANISMS = {
    "dcn": "Explicit multiplicative feature crosses",
    "deepsets": "A permutation-invariant sum or mean shared across a set",
    "pointer": "Attention over positions in the input",
    "gru4rec": "A recurrent GRU state over session events",
    "pool": "Combining complementary aggregation statistics",
    "relations": "Applying a shared function to object pairs and pooling the results",
    "ngram": "Convolutional features at multiple sequence widths",
    "relative": "Attention that depends on relative position",
    "film": "Feature-wise affine modulation conditioned on another signal",
    "fourier": "Mapping coordinates to sine and cosine features",
    "fedformer": "Frequency-domain processing of time series",
    "resnet": "An additive shortcut around a learned feature transformation",
    "channel": "Channel recalibration conditioned on global feature statistics",
    "partial": "Masked convolution with a propagated validity mask",
}

# Admission is explicit. Adding a fragment to a compiler never grants it a citation.
BLOCKS = {
    ("dnn", "dcn"): ("aligned", "outer", "product_order"),
    ("dnn", "deepsets"): ("center", "context"),
    ("gr", "pointer"): (
        "aligned",
        "anchor",
        "engagement",
        "lag",
        "exposure",
        "price",
        "recency",
        "repeats",
    ),
    ("gr", "gru4rec"): (
        "aligned",
        "anchor",
        "engagement",
        "lag",
        "factors",
        "exposure",
        "price",
        "recency",
        "repeats",
    ),
    ("sets", "pool"): ("spread", "association", "peak", "bounds"),
    ("sets", "relations"): (
        "density",
        "neighbors",
        "soft_rank",
        "differences",
        "pair_attention",
    ),
    ("slm", "ngram"): ("start", "end", "12", "18"),
    ("slm", "relative"): ("start", "end", "12", "18"),
    ("tabular", "film"): ("routing", "capacity", "alignment", "contrast", "elements"),
    ("tabular", "fourier"): ("cycles", "aggregate", "bands"),
}

# Local adaptations for the earlier fixed-correction policies.
FIXED = {
    ("dnn", "dcn"): "Apply two cross layers to each query and item row",
    ("dnn", "deepsets"): "Compare each encoded item with the summed slate",
    ("gr", "pointer"): "Gather position weights into group and slot item scores",
    ("gr", "gru4rec"): "Project the final session state to 64 item scores",
    ("sets", "pool"): "Concatenate means, variances and extrema of sensor features",
    ("sets", "relations"): "Encode each sensor and its offsets to peers, then average",
    ("slm", "ngram"): "Pool boundary and global responses to byte convolutions",
    ("slm", "relative"): "Bias attention by byte distance and pool endpoints and mean",
    ("tabular", "film"): "Use the first four inputs to modulate the other twelve",
    ("tabular", "fourier"): "Mix four fixed frequencies per input coordinate",
    ("temporal", "fedformer"): "Mix real, imaginary and magnitude terms of a real FFT",
    ("temporal", "ngram"): "Pool edge and global features of time convolutions",
    ("vision", "resnet"): "Add a two-convolution block before pixel projection",
    ("vision", "channel"): "Gate twelve convolution channels using global means",
    ("vision", "partial"): "Update the mask twice and preserve observed pixels",
}


def retained(recalled, reflection, question):
    """Require a reflection of this exact recall, including the cited records."""
    snapshot = getattr(recalled, "snapshot", None)
    records = getattr(recalled, "evidence", None)
    if (
        not isinstance(reflection, dict)
        or reflection.get("status") != "answered"
        or not isinstance(snapshot, str)
        or not snapshot
        or reflection.get("snapshot") != snapshot
        or getattr(recalled, "question", None) != question
        or reflection.get("question") != question
        or not isinstance(records, dict)
    ):
        return {}
    evidence = reflection.get("evidence")
    if not isinstance(evidence, dict) or any(
        not isinstance(note, dict) or records.get(key) != note
        for key, note in evidence.items()
    ):
        return {}
    return evidence


def branches(family, shape, available, evidence, specialize):
    """Restrict both the design menu and the later compiler inputs."""
    result = {}
    for card in available:
        note = evidence.get(card)
        if card not in PAPERS or not isinstance(note, dict):
            continue
        try:
            fingerprint = sha256(encode(note).encode()).hexdigest()
        except (ValueError, TypeError):
            continue
        if fingerprint != PAPERS[card] or family not in note["families"]:
            continue
        if specialize:
            allowed = BLOCKS.get((family, card), ())
            if not allowed:
                continue
            menu = specialists.FAMILIES[family].MENU.get(card, {})
            choices = {block: menu[block] for block in allowed if block in menu}
            if choices:
                result[card] = choices
        elif (family, card) in FIXED:
            result[card] = corrections.source(family, shape, card)
    return result


def provenance(packet, plan, fingerprint):
    """Separate the cited component from the local design and prospective test."""
    card = plan["card"]
    reflection = packet["reflection"]
    note = reflection["evidence"][card]
    state = packet["state"]
    block = plan.get("block")
    mode = plan.get("mode", "residual")
    leader = state["leader"]["trial"]
    description = (
        packet["branches"][card][block] if block else FIXED[state["family"], card]
    )
    comparison = packet.get("comparison")
    if comparison:
        target = f"reach {comparison['target_score']!r} or {comparison['direction']}"
    else:
        target = f"improve on T{leader}"
    return {
        "snapshot": reflection["snapshot"],
        "paper": {
            "card": card,
            "title": note["title"],
            "url": note["url"],
            "mechanism": MECHANISMS[card],
            "limit": note["limit"],
            "control": note["check"],
        },
        "adaptation": {
            "family": state["family"],
            "block": block,
            "description": description,
            "head": plan.get("head", "linear"),
            "mode": mode,
            "parent": leader if mode == "residual" else None,
            "program_key": fingerprint,
        },
        "anchor": plan["anchor"],
        "test": f"On validation, {state['metric']} must {target}.",
    }


def hypothesis(proof):
    """Only trusted fields enter the trial record. Free text stays in the audit."""
    paper, local = proof["paper"], proof["adaptation"]
    model = f"{local['mode']} model with {local['head']} head"
    if local["parent"] is not None:
        model += f" on T{local['parent']}"
    return (
        f"{paper['mechanism']} ({paper['url']}). "
        f"Untested task adaptation after T{proof['anchor']} ({model}). "
        f"{local['description'].rstrip('.')}. {proof['test']}"
    )
