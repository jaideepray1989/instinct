import torch


def score(trial, domain, family, f):
    music = domain == "music"
    net = f["neural"]
    z = (net - net.mean(1, keepdim=True)) / net.std(1, keepdim=True).clamp_min(.25)
    semantic = .55 * f["title"] + .45 * f["title_c"]
    forward = torch.expm1(f["forward"])
    reverse = torch.expm1(f["reverse"])
    tied = torch.expm1(f["same_day"])
    if trial == 4:
        pairs = .42 * forward + .28 * reverse + .30 * tied
        collab = .68 * torch.log1p(pairs) + 1.20 * f["graph"]
        return (.24 * z + collab + .55 * f["pop"]
                + 1.65 * semantic + (2.35 if music else .15) * f["desc_c"])

    # Favor later reviews and nearby transitions in the sequence.
    recent = torch.expm1(f["recent"])
    if trial == 5:
        pairs = .52 * forward + .22 * recent + .14 * reverse + .12 * tied
        # Add a floor to pair mass to shrink isolated transitions.
        transition = torch.log1p(.55 * pairs)
        return (.15 * z + 1.30 * transition + .83 * f["graph"]
                + (.67 if music else .89) * f["pop"]
                + 1.5 * semantic + .8 * f["decay"]
                + (1.65 if music else .7) * f["desc_c"])

    # Rely more on shared reviewers. Suppress unreliable single links
    # through low-count candidates while preserving repeat associations.
    pairs = .45 * forward + .16 * recent + .22 * reverse + .17 * tied
    trust = torch.sigmoid(f["pop"] - 1.45).sqrt()
    collab = .65 * torch.log1p(pairs * trust) + 1.6 * torch.log1p(
        torch.expm1(f["graph"]) * trust)
    return (.12 * z + collab + .17 * f["pop"] + 2.0 * semantic
            + (1.65 if music else .7) * f["desc_c"] + .4 * f["category"])
