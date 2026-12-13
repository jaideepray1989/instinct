import torch


def score(trial, domain, family, f):
    music = domain == "music"
    net = f["neural"]
    z = (net - net.mean(dim=1, keepdim=True)) / net.std(
        dim=1, keepdim=True, unbiased=False
    ).clamp_min(1e-5)
    z = z.clamp(-4.0, 4.0)
    learned = {"gr": 0.27, "slm": 0.40, "dnn": 0.35}[family] * z
    fw, rev, near = f["forward"], f["reverse"], f["recent"]
    g, day = f["graph"], f["same_day"]
    title, center = f["title"], f["title_c"]
    cat, brand = f["category"], f["brand"]
    pop = f["pop"]

    if trial == 1:
        # Count a pair observed in either direction without charging twice
        # for the same observation in the three- and five-item windows.
        pairs = (0.65 * torch.expm1(fw) + 0.43 * torch.expm1(rev)
                 + 0.22 * torch.expm1(near) + 0.30 * torch.expm1(day))
        links = 1.04 * torch.log1p(pairs) + 0.87 * g
        text = (1.30 * title + 1.25 * center + 0.65 * f["decay"]
                + 1.55 * f["desc_c"])
        facets = (1.20 if music else 0.88) * cat.sqrt() + 1.30 * brand.sqrt()
        return links + learned + 0.73 * pop + text + facets

    if trial == 2:
        # Keep missing descriptions neutral and reward exceptional matches.
        recency = 0.45 * (f["length"] - 1.0).clamp(0, 4) / 4.0
        t = (1.0 - recency) * title + recency * f["decay"]
        tc = center.clamp_min(0)
        dc = f["desc_c"].clamp_min(0)
        content = ((2.8 if music else 3.4) * t + 2.4 * tc + 1.8 * tc.square()
                   + 2.7 * dc + 1.7 * dc.square())
        facets = (1.9 if music else 1.45) * cat.sqrt() + 2.15 * brand.sqrt()
        links = (0.68 * torch.maximum(fw, 0.77 * rev) + 0.23 * near
                 + 0.30 * day + 0.66 * g)
        return links + content + facets + 1.42 * learned + 0.55 * pop

    # Remove part of the contribution of a single edge. The remaining
    # evidence grows more quickly as additional reviewers support a pair.
    both = torch.minimum(fw, rev)
    pair = torch.log1p(torch.expm1(fw) + 0.85 * torch.expm1(rev)
                       + 0.57 * torch.expm1(day))
    support = (pair - 0.90).clamp_min(0)
    links = (0.53 * pair + 0.73 * support + 0.30 * both + 0.19 * near
             + (1.63 if music else 1.37) * g)
    context = (1.05 * title + 0.75 * center + 0.93 * f["desc_c"]
               + 0.76 * cat + 1.2 * brand)
    return links + context + 0.90 * pop + 0.80 * learned
