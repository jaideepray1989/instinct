import torch


def score(trial, domain, family, f):
    music = domain == "music"
    title, centered = f["title"], f["title_c"]
    desc = f["desc_c"]
    brand, category = f["brand"], f["category"]
    pop, graph = f["pop"], f["graph"]

    if trial == 1:
        # Preserve the original scale and add signals for sparse transitions.
        meta = (1.6 * brand + 0.45 * category if music else
                1.1 * brand + 1.35 * category)
        return (f["base"] + 1.25 * graph + 0.48 * f["reverse"]
                + 0.38 * f["same_day"] + 0.5 * f["recent"]
                + 1.5 * centered + 1.8 * desc + meta + 0.25 * pop)

    neural = f["neural"]
    z = (neural - neural.mean(dim=1, keepdim=True)) / (
        neural.std(dim=1, unbiased=False, keepdim=True).clamp_min(0.02))
    learned = 2.5 * torch.tanh(z / 2.5)

    if trial == 2:
        # Give recent interests a vote without forgetting the full prefix.
        text = 0.38 * centered + 0.30 * title + 0.32 * f["decay"]
        content = ((8.0 if music else 6.3) * text
                   + (4.4 if music else 2.9) * desc
                   + (2.1 if music else 1.6) * torch.sqrt(brand)
                   + (0.6 if music else 2.1) * category)
        link = (0.72 * f["forward"] + 0.35 * f["recent"]
                + 0.38 * f["reverse"] + 0.36 * f["same_day"] + graph)
        return (content + 3.6 * torch.tanh(link / 3.6)
                + (0.83 if music else 0.91) * pop + 0.39 * learned)

    # Multiple edge tables can reflect the very same training review.
    pooled = (0.65 * torch.expm1(f["forward"])
              + 0.42 * torch.expm1(f["recent"])
              + 0.43 * torch.expm1(f["reverse"])
              + 0.34 * torch.expm1(f["same_day"])
              + 3.6 * torch.expm1(graph))
    support = torch.expm1(pop)
    reliability = (support + 0.5) / (support + 3.0)
    links = torch.log1p(reliability * pooled)
    content = (1.7 * title + 1.55 * centered + 1.3 * desc
               + (1.3 if music else 0.85) * brand
               + (0.38 if music else 0.95) * category)
    return ((1.85 if music else 1.58) * links + 0.87 * pop
            + content + 0.26 * learned)
