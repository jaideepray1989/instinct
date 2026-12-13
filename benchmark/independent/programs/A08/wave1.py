import torch


def score(trial, domain, family, f):
    music = domain == "music"
    raw = f["neural"]
    centered = raw - raw.mean(dim=1, keepdim=True)
    scale = centered.square().mean(dim=1, keepdim=True).clamp_min(0.01).sqrt()
    network = 3.0 * torch.tanh(centered / (3.0 * scale))
    learned = {"gr": 0.17, "slm": 0.22, "dnn": 0.20}[family] * network

    pop = f["pop"]
    forward, reverse = f["forward"], f["reverse"]
    graph, day = f["graph"], f["same_day"]
    recent = f["recent"]
    title, tc, dc = f["title"], f["title_c"], f["desc_c"]
    brand, cat = f["brand"], f["category"]

    if trial == 1:
        cf = (0.59 * forward + 0.23 * recent + 0.36 * reverse
              + 1.04 * graph + 0.18 * day)
        if music:
            return (learned + cf + 0.55 * pop + 2.05 * tc + 1.10 * dc
                    + 0.80 * title + 1.40 * cat + 1.15 * brand)
        return (learned + cf + 0.87 * pop + 1.32 * tc + 0.66 * dc
                + 0.70 * title + 0.85 * cat + 0.87 * brand)

    if trial == 2:
        weight = 0.45 * (f["length"] - 1.0).clamp(0.0, 4.0) / 4.0
        intent = (1.0 - weight) * title + weight * f["decay"]
        cf = 0.32 * forward + 0.16 * recent + 0.18 * reverse + 0.49 * graph + 0.10 * day
        if music:
            return (learned + cf + 0.60 * pop + 3.10 * intent + 3.15 * tc
                    + 2.45 * dc + 2.25 * cat + 2.40 * brand)
        return (learned + cf + 0.98 * pop + 1.85 * intent + 2.10 * tc
                + 1.40 * dc + 1.50 * cat + 1.65 * brand)

    edges = (0.48 * forward.expm1() + 0.24 * reverse.expm1()
             + 0.22 * recent.expm1() + 0.12 * day.expm1()
             + 2.15 * graph.expm1())
    # The supplied edge normalization divides by the square root of item frequency.
    # Partially undo this discount when estimating how much to trust a link.
    support = edges * torch.exp(0.32 * (pop - 2.0))
    gain = torch.log1p(0.21 * support)
    confidence = support / (support + 14.0)
    if music:
        affinity = 2.55 * tc + 1.75 * dc + 1.50 * cat + 1.60 * brand + title
        prior = 0.32 * pop
    else:
        affinity = 1.70 * tc + 0.95 * dc + 1.05 * cat + brand + 0.70 * title
        prior = 0.59 * pop
    return learned + prior + 1.68 * gain + (0.85 + 0.50 * confidence) * affinity
