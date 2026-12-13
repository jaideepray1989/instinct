import torch


def score(trial, domain, family, f):
    music = domain == "music"
    centered = f["neural"] - f["neural"].mean(dim=1, keepdim=True)
    scale = centered.square().mean(dim=1, keepdim=True).sqrt().clamp_min(0.05)
    net = 3.0 * torch.tanh(centered / (3.0 * scale))
    pop = f["pop"]
    g = f["graph"]
    fw, rv = f["forward"], f["reverse"]
    rec, day = f["recent"], f["same_day"]
    t, tc, dc = f["title"], f["title_c"], f["desc_c"]
    cat, brand = f["category"], f["brand"]
    text = 1.35 * t + 1.65 * tc + 1.25 * dc + 0.65 * f["decay"]
    meta = 0.73 * cat + 0.45 * brand

    if trial == 4:
        # Keep the multi-signal agreement bonus, but shift weight toward
        # co-reviewers across the full history. Correct for item frequency.
        weight = (5.0 / f["length"].clamp_min(1.0)).pow(0.17)
        links = 0.77 * fw + 0.29 * rec + 0.59 * rv + 0.54 * day
        if music:
            return (weight * (links + 2.55 * g) + 0.56 * text
                    + meta + 1.02 * pop + 0.14 * net)
        return (weight * (links + 2.05 * g) + 0.8 * text
                + 0.69 * meta + 1.13 * pop + 0.24 * net)

    if trial == 5:
        # Reviewer edges include purchases far apart in the sequence.
        # Increase resolution for weak graph edges and use temporal counts
        # only as a pooled secondary signal, avoiding a triple reward
        # for one reviewer appearing in recent, forward and graph.
        graph = torch.log1p(3.5 * g.expm1())
        counts = (0.72 * fw.expm1() + 0.32 * rec.expm1()
                  + 0.77 * rv.expm1() + 0.80 * day.expm1())
        edge = torch.log1p(counts)
        if music:
            return (2.6 * graph + 0.52 * edge + 0.64 * pop
                    + 0.33 * text + 0.61 * meta + 0.075 * net)
        return (2.25 * graph + 0.67 * edge + 0.77 * pop
                + 0.62 * text + 0.4 * meta + 0.14 * net)

    # A more directional model. Emphasize candidates following the
    # prefix and allow popularity to compensate for sparse pair counts.
    # On instruments, keep the pooled edges that worked with raw logits.
    if music:
        temporal = 1.15 * fw + 0.67 * rec + 0.41 * rv + 0.29 * day
        return (temporal + 1.34 * g + 1.26 * pop + 0.24 * net
                + 0.73 * text + 1.21 * cat + 0.36 * brand)
    pooled = (0.82 * fw.expm1() + 0.48 * rec.expm1()
              + 0.53 * rv.expm1() + 0.49 * day.expm1()
              + 2.7 * g.expm1())
    return (1.60 * torch.log1p(pooled) + 0.49 * g + 0.8 * pop
            + 0.73 * f["neural"] + 2.35 * t + 1.23 * tc
            + 1.02 * f["decay"] + 0.9 * dc + 0.53 * cat + 0.42 * brand)
