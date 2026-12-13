import torch


def score(trial, domain, family, f):
    music = domain == "music"
    neural = f["neural"]
    z = (neural - neural.mean(1, keepdim=True)) / neural.std(
        1, unbiased=False, keepdim=True).clamp_min(0.02)
    network = 2.5 * torch.tanh(z / 2.5)
    pop = f["pop"]
    support = torch.expm1(pop)
    title = f["title"]
    center = f["title_c"]
    desc = f["desc_c"]
    brand = f["brand"]
    category = f["category"]
    forward = f["forward"]
    recent = f["recent"]
    reverse = f["reverse"]
    day = f["same_day"]
    graph = f["graph"]

    if trial == 4:
        if music:
            # Preserve direction and increase the influence of shared reviewers.
            edges = (1.65 * forward + 0.68 * recent + 0.54 * reverse
                     + 0.46 * day + 2.05 * graph)
            text = 3.4 * title + 1.5 * center + 1.65 * desc + 0.65 * f["decay"]
            return (edges + text + 1.45 * brand + 0.48 * category
                    + 1.09 * pop + 0.4 * network)
        # Reduce the weight of weak associations relative to the prior.
        pooled = (0.65 * torch.expm1(forward) + 0.42 * torch.expm1(recent)
                  + 0.43 * torch.expm1(reverse) + 0.34 * torch.expm1(day)
                  + 3.6 * torch.expm1(graph))
        trust = (support + 0.5) / (support + 4.0)
        edges = torch.log1p(0.48 * trust * pooled)
        return (1.17 * edges + 1.16 * pop + 1.15 * title + 0.98 * center
                + 0.90 * desc + 0.74 * brand + 0.69 * category + 0.18 * network)

    if trial == 5:
        # Inverse-degree edges give more weight to focused reviewers.
        # Use the time-ordered edges to break ties between similar neighbors.
        if music:
            links = (3.65 * graph + 0.86 * forward + 0.42 * recent
                     + 0.30 * reverse + 0.33 * day)
            content = (2.0 * title + 1.9 * center + 1.35 * desc
                       + 1.55 * brand + 0.5 * category)
            return links + content + 1.16 * pop + 0.25 * network
        links = (1.42 * graph + 0.39 * forward + 0.18 * recent
                 + 0.18 * reverse + 0.20 * day)
        content = (1.5 * title + 1.40 * center + 1.2 * desc
                   + 1.0 * brand + 0.88 * category)
        return links + content + 0.98 * pop + 0.28 * network

    # Use a larger smoothing constant before taking logs. This keeps
    # repeated support informative while reducing the first edge bonus.
    # Pool recent with forward, since the two tables can overlap.
    ordered = 0.69 * torch.expm1(forward) + 0.31 * torch.expm1(recent)
    undirected = torch.expm1(graph)
    other = 0.55 * torch.expm1(reverse) + 0.45 * torch.expm1(day)
    trust = (support + 1.0) / (support + 3.5)
    if music:
        links = (2.68 * torch.log1p(0.28 * trust * ordered)
                 + 1.9 * torch.log1p(0.72 * undirected)
                 + 0.95 * torch.log1p(0.34 * other))
        return (links + 0.82 * pop + 0.32 * network + 3.8 * title
                + 1.6 * center + 2.1 * desc + 1.75 * brand + 0.52 * category)
    links = (1.18 * torch.log1p(0.19 * trust * ordered)
             + 1.05 * torch.log1p(0.50 * undirected)
             + 0.62 * torch.log1p(0.21 * other))
    return (links + 0.84 * pop + 0.18 * network + 1.8 * title
            + 1.3 * center + 1.45 * desc + 0.87 * brand + 0.66 * category)
