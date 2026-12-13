import torch


def score(trial, domain, family, f):
    music = domain == "music"
    logits = f["neural"]
    centered = logits - logits.mean(dim=1, keepdim=True)
    z = centered / (0.16 + centered.square().mean(dim=1, keepdim=True)).sqrt()
    neural = 4.0 * torch.tanh(z / 4.0)
    fw, rc, rv = f["forward"], f["recent"], f["reverse"]
    graph, day = f["graph"], f["same_day"]
    title, desc = f["title_c"], f["desc_c"]
    cat, brand, pop = f["category"], f["brand"], f["pop"]

    if trial == 4:
        # Raise the popularity prior and rely less on weak text matches.
        edges = 1.55 * graph + 0.40 * fw + 0.24 * rc + 0.22 * rv + 0.19 * day
        text = (1.12 * title + 1.45 * desc if music
                else 0.85 * title + 0.42 * desc)
        return (edges + (0.99 if music else 1.18) * pop + text
                + 0.35 * cat + 0.45 * brand + 0.09 * neural)

    if trial == 5:
        # Long-range co-reviews and same-date matches capture related
        # products even when the two reviewers bought them in a different order.
        edges = 2.65 * graph + 0.24 * fw + 0.18 * rc + 0.24 * rv + 0.36 * day
        text = 1.20 * title + (1.45 if music else 0.56) * desc
        return (edges + (0.69 if music else 0.81) * pop + text
                + 0.40 * cat + 0.50 * brand + 0.07 * neural)

    # Undo part of the degree normalization before compressing edge
    # weights. This preserves evidence from weak links to popular items.
    scale = torch.exp(0.32 * (pop - (3.2 if music else 2.8)))
    transitions = (0.56 * fw.expm1() + 0.44 * rc.expm1()
                   + 0.17 * rv.expm1() + 0.13 * day.expm1())
    edges = (1.48 * torch.log1p(1.65 * scale * graph.expm1())
             + 0.88 * torch.log1p(scale * transitions))
    # Keep an additional bonus for very close semantic matches.
    text = (1.30 * title + (1.6 if music else 0.7) * desc
            + 1.85 * (title - 0.42).clamp_min(0.0)
            + (1.25 if music else 0.4) * (desc - 0.50).clamp_min(0.0))
    return (edges + (0.54 if music else 0.65) * pop + text
            + 0.44 * cat + 0.65 * brand + 0.12 * neural)
