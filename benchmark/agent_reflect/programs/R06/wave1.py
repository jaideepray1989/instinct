import torch


def score(trial, domain, family, f):
    music = domain == "music"
    if trial == 1:
        # Keep unobserved descriptions neutral.
        return f["base"] + (2.0 if music else 2.5) * f["desc_c"]

    # Standardize the trained component across items, capping its gain
    # when the model produces a near-constant vector.
    net = f["neural"]
    z = (net - net.mean(1, keepdim=True)) / net.std(1, keepdim=True).clamp_min(.25)
    semantic = .55 * f["title"] + .45 * f["title_c"]
    if trial == 2:
        # Pool overlapping edge counts before compression.
        pairs = (.42 * torch.expm1(f["forward"]) +
                 .28 * torch.expm1(f["reverse"]) +
                 .3 * torch.expm1(f["same_day"]))
        collab = .68 * torch.log1p(pairs) + 1.20 * f["graph"]
        return (.24 * z + collab + .55 * f["pop"]
                + 1.65 * semantic + .85 * f["desc_c"])
    # Allow a close semantic neighbor to outrank isolated edges.
    return (.30 * z + .53 * f["pop"] + .55 * f["forward"]
            + .33 * f["graph"] + 4.85 * semantic + 2.65 * f["desc_c"]
            + (.65 if music else .45) * f["category"] + .40 * f["brand"])
