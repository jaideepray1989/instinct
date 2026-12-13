import torch


def score(trial, domain, family, f):
    music = domain == "music"
    pop = f["pop"]
    logits = f["neural"]
    # Keep the magnitude of the learned term comparable across architectures.
    z = (logits - logits.mean(1, keepdim=True)) / logits.std(
        1, unbiased=False, keepdim=True
    ).clamp_min(0.05)
    learned = z.clamp(-4.0, 4.0) * (0.18 if family == "slm" else 0.14)
    forward, reverse = f["forward"], f["reverse"]
    graph, recent, same = f["graph"], f["recent"], f["same_day"]
    tc, dc = f["title_c"], f["desc_c"]
    title = 0.55 * tc + 0.30 * f["title"] + 0.15 * f["decay"]
    metadata = (0.60 if music else 0.42) * f["category"] + 0.80 * f["brand"]

    if trial == 1:
        # Pool overlapping relations in count space so an edge that occurs
        # in several windows cannot collect the full log bonus repeatedly.
        pool = torch.log1p(
            torch.expm1(forward) + 0.40 * torch.expm1(recent)
            + 0.65 * torch.expm1(reverse) + 0.85 * torch.expm1(same)
        )
        if music:
            return (1.10 * graph + 0.81 * pool + 0.60 * pop + 1.20 * title
                    + 1.10 * dc + 0.75 * metadata + learned)
        return (0.84 * graph + 0.74 * pool + 0.79 * pop + 1.15 * title
                + 0.62 * dc + 0.70 * metadata + learned)

    if trial == 2:
        # Missing descriptions give neutral evidence. Strong agreement
        # deserves extra weight when both fields are available.
        agreement = torch.minimum(tc, dc).clamp_min(0.0)
        affinity = (0.48 * forward + 0.15 * recent + 0.22 * reverse
                    + 0.22 * same + 0.55 * graph)
        if music:
            text = 2.5 * title + 3.0 * dc + 1.3 * agreement + 1.5 * metadata
            return affinity + text + 0.56 * pop + 1.3 * learned
        text = 3.0 * title + 1.25 * dc + agreement + 1.15 * metadata
        return affinity + text + 0.71 * pop + 1.3 * learned

    # Dampen the advantage of rare candidates with only one training edge.
    # A longer history also has more chances to create incidental links.
    evidence = (torch.expm1(graph) + 0.19 * torch.expm1(forward)
                + 0.07 * torch.expm1(recent) + 0.10 * torch.expm1(reverse)
                + 0.12 * torch.expm1(same))
    support = torch.sqrt(1.0 + 6.0 * torch.exp(-pop))
    size = (f["length"].clamp_min(1.0) / 4.0).sqrt()
    lift = torch.log1p(evidence / (support * size))
    if music:
        return (0.90 * pop + 1.88 * lift + 0.90 * title + 0.90 * dc
                + 0.5 * metadata + 0.65 * learned)
    return (1.00 * pop + 1.24 * lift + 0.62 * title + 0.36 * dc
            + 0.42 * metadata + 0.65 * learned)
