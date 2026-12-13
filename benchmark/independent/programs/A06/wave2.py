import torch


def score(trial, domain, family, f):
    music = domain == "music"
    logits = f["neural"]
    z = (logits - logits.mean(1, keepdim=True)) / logits.std(
        1, unbiased=False, keepdim=True
    ).clamp_min(0.05)
    learned = z.clamp(-4.0, 4.0) * (0.18 if family == "slm" else 0.14)
    pop = f["pop"]
    graph = f["graph"]
    forward = torch.expm1(f["forward"])
    recent = torch.expm1(f["recent"])
    reverse = torch.expm1(f["reverse"])
    tied = torch.expm1(f["same_day"])
    pool = torch.log1p(forward + 0.40 * recent + 0.65 * reverse + 0.85 * tied)
    title = 0.55 * f["title_c"] + 0.30 * f["title"] + 0.15 * f["decay"]
    dc = f["desc_c"]
    metadata = (0.60 if music else 0.42) * f["category"] + 0.80 * f["brand"]
    if music:
        content = 1.20 * title + 1.10 * dc + 0.75 * metadata
    else:
        content = 1.15 * title + 0.62 * dc + 0.70 * metadata

    if trial == 4:
        # Trial 1 with a weaker prior. Keep the rest fixed for comparison.
        if music:
            return 1.10 * graph + 0.81 * pool + 0.33 * pop + content + learned
        return 0.84 * graph + 0.74 * pool + 0.51 * pop + content + learned

    if trial == 5:
        # Let a strong directional signal break ties between close neighbors.
        # The ratio distinguishes consistent direction from simply more links.
        sequence = torch.log1p(forward + 0.95 * recent)
        direction = sequence - torch.log1p(0.5 * (forward + reverse))
        if music:
            return (1.12 * graph + 0.83 * pool + 0.55 * pop + 0.31 * direction
                    + content + 0.45 * dc + 0.55 * learned)
        return (0.90 * graph + 0.73 * pool + 0.74 * pop + 0.33 * direction
                + content + 0.45 * f["brand"] + learned)

    # Increase the leverage of inverse-degree weights even for weak edges.
    # Reduce the overlapping pair term, particularly in the larger catalog.
    focused = torch.log1p(4.0 * torch.expm1(graph))
    if music:
        return (1.42 * focused + 0.45 * pool + 0.52 * pop
                + 0.81 * content + 0.48 * learned)
    return (1.22 * focused + 0.50 * pool + 0.68 * pop
            + 0.91 * content + 0.78 * learned)
