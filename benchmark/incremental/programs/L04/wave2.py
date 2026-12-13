import torch


def score(trial, domain, family, f):
    music = domain == "music"
    forward = torch.expm1(f["forward"])
    recent = torch.expm1(f["recent"])
    reverse = torch.expm1(f["reverse"])
    graph = torch.expm1(f["graph"])
    same_day = torch.expm1(f["same_day"])

    if trial == 4:
        # Stronger reviewer affinity, with a popularity correction for
        # degree normalization and a smaller network weight.
        links = torch.log1p(forward + 0.45 * recent + 0.6 * reverse
                            + 14.0 * graph + 0.22 * same_day)
        return (1.95 * links + 0.22 * f["neural"]
                + (0.78 if music else 1.0) * f["pop"]
                + 1.8 * f["title"] + 1.35 * f["title_c"]
                + (3.1 if music else 1.8) * f["desc_c"]
                + 0.8 * f["category"] + 0.4 * f["brand"])

    if trial == 5:
        # Retain stronger short-range ordering. Give centered descriptions
        # more weight where they helped most in the first wave.
        links = torch.log1p(forward + 1.3 * recent + 0.35 * reverse
                            + 2.5 * graph + 0.035 * same_day)
        return (1.95 * links + (0.65 if family == "gr" else 0.45) * f["neural"]
                + (0.48 if music else 0.75) * f["pop"]
                + 2.8 * f["title"] + 1.6 * f["title_c"]
                + (4.8 if music else 2.3) * f["desc_c"]
                + (1.45 if music else 0.9) * f["category"]
                + 0.5 * f["brand"])

    # Compress different types of evidence separately. An item supported
    # by several views can outrank an isolated strong edge.
    directed = torch.log1p(forward + 0.55 * recent)
    shared = torch.log1p(8.0 * graph + 0.25 * reverse + 0.10 * same_day)
    return (1.05 * directed + 1.20 * shared + 0.28 * f["reverse"]
            + 0.33 * f["neural"] + (0.65 if music else 0.85) * f["pop"]
            + 2.3 * f["title"] + 1.5 * f["title_c"]
            + (3.8 if music else 2.0) * f["desc_c"]
            + 1.0 * f["category"] + 0.6 * f["brand"])
