import torch


def score(trial, domain, family, f):
    music = domain == "music"
    pop = f["pop"]
    raw = f["neural"]
    diff = raw - raw.mean(dim=1, keepdim=True)
    z = diff / diff.square().mean(dim=1, keepdim=True).clamp_min(0.01).sqrt()
    net = 3.0 * torch.tanh(z / 3.0)
    if music:
        net = net * {"gr": 0.22, "slm": 0.17, "dnn": 0.14}[family]
    else:
        net = net * {"gr": 0.10, "slm": 0.25, "dnn": 0.17}[family]

    fw, rc, rv = f["forward"], f["recent"], f["reverse"]
    g, day = f["graph"], f["same_day"]
    t, tc, dc = f["title"], f["title_c"], f["desc_c"]
    cat, brand = f["category"], f["brand"]

    if trial == 4:
        if music:
            # Keep the five edge signals separate but favor forward over reverse.
            cf = 0.78 * fw + 0.24 * rc + 0.24 * rv + 1.20 * g + 0.14 * day
            affinity = 1.68 * tc + 1.05 * dc + 0.62 * t + 1.19 * cat + 0.87 * brand
            return cf + 0.51 * pop + affinity + 0.85 * net
        # Shrink weak links further and raise the prior for popular instruments.
        edges = (0.46 * fw.expm1() + 0.20 * rc.expm1() + 0.24 * rv.expm1()
                 + 0.14 * day.expm1() + 2.65 * g.expm1())
        support = edges * torch.exp(0.36 * (pop - 2.0))
        cf = 1.59 * torch.log1p(0.165 * support)
        affinity = 1.50 * tc + 0.85 * dc + 0.64 * t + 0.94 * cat + 0.95 * brand
        return cf + 0.74 * pop + (0.90 + 0.33 * support / (support + 14)) * affinity + net

    # Category agreement conveys less information when many products match.
    cat = cat / (1.0 + 4.0 * cat.mean(dim=1, keepdim=True))
    if trial == 5:
        # Favor associations from reviewers with short histories. Keep some
        # directional evidence without multiplying several correlated counts.
        directional = (0.66 * fw.expm1() + 0.26 * rc.expm1()
                       + 0.16 * rv.expm1() + 0.15 * day.expm1())
        cf = 1.85 * g + 0.67 * torch.log1p(0.50 * directional)
        # Preserve strong matches in the tails while damping weak similarities.
        text = (1.08 * tc + 0.62 * dc + 0.51 * t
                + 2.10 * (tc - 0.32).relu() + 1.93 * (dc - 0.29).relu())
        if music:
            return cf + 0.63 * pop + text + 1.32 * cat + 1.04 * brand + 0.65 * net
        return cf + 0.96 * pop + 0.87 * text + 0.91 * cat + 0.73 * brand + 0.75 * net

    # Pool recent and longer transitions before taking logs. Reverse links
    # contribute mostly through the undirected graph, which also covers pairs
    # with no transition inside the five-item window.
    directional = (0.62 * fw.expm1() + 0.58 * rc.expm1()
                   + 0.10 * rv.expm1() + 0.11 * day.expm1())
    intent = 0.67 * t + 0.33 * f["decay"]
    if music:
        cf = 1.29 * torch.log1p(0.46 * directional) + 0.90 * g
        affinity = 1.77 * tc + 1.40 * dc + 0.82 * intent + 1.53 * cat + 1.35 * brand
        return cf + 0.36 * pop + affinity + 1.45 * net
    # Interpolate toward popularity and semantic evidence for short prefixes.
    confidence = (f["length"] - 1).clamp(0, 4) / 4
    cf = torch.log1p(0.32 * directional) + 0.89 * g
    affinity = 1.36 * tc + 0.91 * dc + 0.96 * intent + 1.16 * cat + 1.04 * brand
    return (0.71 + 0.40 * confidence) * cf + 0.86 * pop + affinity + 1.57 * net
