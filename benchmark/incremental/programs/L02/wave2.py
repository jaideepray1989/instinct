import torch


def score(trial, domain, family, f):
    music = domain == "music"
    neural = f["neural"]
    z = (neural - neural.mean(1, keepdim=True)) / neural.std(1, keepdim=True).clamp_min(0.05)
    net = z.clamp(-3, 4)
    forward = torch.expm1(f["forward"])
    recent = torch.expm1(f["recent"])
    reverse = torch.expm1(f["reverse"])
    graph = torch.expm1(f["graph"])
    tied = torch.expm1(f["same_day"])
    content = (1.25 * f["title_c"] + 1.15 * f["title"] + 1.45 * f["desc_c"]
               + 0.4 * f["brand"] + 0.35 * f["category"])

    if trial == 4:
        # Increase the influence of the shared-reviewer neighborhood.
        edges = torch.log1p(0.5 * forward + 0.35 * recent + 0.45 * reverse
                            + 7.0 * graph + 0.12 * tied)
        return (2.45 * edges + 0.11 * net + 0.68 * content
                + (0.81 if music else 0.95) * f["pop"])

    if trial == 5:
        # Emphasize directed transitions. Reward corroboration from a
        # second relationship without requiring it for every candidate.
        sequence = torch.log1p(0.8 * forward + 1.1 * recent)
        neighbors = torch.log1p(0.75 * reverse + 3.2 * graph + 0.22 * tied)
        pooled = torch.log1p(0.65 * forward + 0.8 * recent
                             + 0.55 * reverse + 2.0 * graph + 0.14 * tied)
        return (1.35 * pooled + 0.86 * sequence + 0.55 * neighbors
                + 0.17 * net + 0.72 * content + 0.76 * f["pop"])

    # Retain the wave-one edge mixture and increase the item prior to
    # offset the square-root denominator in the normalized counts.
    links = torch.log1p(0.65 * forward + 0.45 * recent + 0.6 * reverse
                        + 2.5 * graph + 0.15 * tied)
    return (2.35 * links + (1.26 if music else 1.48) * f["pop"] + 0.12 * net
            + 0.88 * content)
