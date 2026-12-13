import torch


def score(trial, domain, family, f):
    music = domain == "music"
    neural = f["neural"]
    if trial == 1:
        # Preserve most of the original directed score and use descriptions
        # as a second semantic signal.
        return (0.85 * neural + 1.55 * f["forward"] + 0.35 * f["recent"]
                + 0.20 * f["reverse"] + 0.25 * f["graph"]
                + 3.8 * f["title"] + 1.1 * f["title_c"] + 2.9 * f["desc_c"]
                + 0.55 * f["category"] + 0.75 * f["brand"] + 0.3 * f["pop"])

    # Mix edge weights before taking logs. Repeated graph paths share
    # evidence and should not each receive a full log-scale boost.
    links = torch.log1p(0.65 * torch.expm1(f["forward"])
                        + 0.45 * torch.expm1(f["recent"])
                        + 0.6 * torch.expm1(f["reverse"])
                        + 2.5 * torch.expm1(f["graph"])
                        + 0.15 * torch.expm1(f["same_day"]))
    z = (neural - neural.mean(1, keepdim=True)) / neural.std(1, keepdim=True).clamp_min(0.05)
    if trial == 2:
        # Neighbor-dominated ranking, retaining a popularity prior.
        return (0.18 * z.clamp(-3, 4) + 2.35 * links + 0.85 * f["pop"]
                + 1.25 * f["title_c"] + 1.15 * f["title"] + 1.45 * f["desc_c"]
                + 0.4 * f["brand"] + 0.35 * f["category"])

    # Allow semantic matches from outside the observed neighborhoods.
    semantic = (3. * f["title_c"] + 1.5 * f["decay"] + 2.6 * f["title"]
                + (5.2 if music else 3.8) * f["desc_c"])
    attributes = (2.4 if music else 1.45) * f["brand"] + 1.4 * f["category"]
    return (0.28 * z.clamp(-3, 4) + 1.2 * links + 0.7 * f["pop"]
            + semantic + attributes)
