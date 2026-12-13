import torch


def score(trial, domain, family, f):
    music = domain == "music"
    raw = f["neural"]
    z = (raw - raw.mean(1, keepdim=True)) / (
        raw.std(1, keepdim=True, unbiased=False) + 1e-5
    )
    gain = ({"gr": 0.18, "slm": 0.13, "dnn": 0.11} if music else
            {"gr": 0.10, "slm": 0.19, "dnn": 0.23})
    learned = gain[family] * 2.5 * torch.tanh(0.4 * z)
    p = f["pop"]
    g, a, b = f["graph"], f["forward"], f["reverse"]
    r, s = f["recent"], f["same_day"]
    t = 0.44 * f["title_c"] + 0.32 * f["title"] + 0.24 * f["decay"]
    d = f["desc_c"]
    category, brand = f["category"], f["brand"]
    attrs = ((0.55 if music else 0.65) * category
             + (1.3 if music else 0.65) * brand)
    text = (2.25 if music else 1.95) * t + 0.80 * d
    if trial == 4:
        # Favor observed direction and the shorter context without discarding
        # the evidence for affinity in undirected and reverse edges.
        links = 1.03 * g + 0.94 * a + 0.13 * b + 0.28 * r + 0.22 * s
        return links + (0.85 if music else 1.08) * p + text + attrs + learned

    if trial == 5:
        # Keep the winning edges. Reserve the largest text boost for unusually
        # close matches, especially when the product descriptions agree.
        links = 1.25 * g + 0.53 * a + 0.24 * b + 0.29 * s + 0.18 * r
        affinity = (3.1 if music else 2.85) * t + (1.85 if music else 1.18) * d
        agreement = torch.relu(f["title_c"]) * torch.relu(d)
        return (links + (0.72 if music else 0.96) * p + affinity
                + 1.6 * agreement + 1.62 * attrs + 0.84 * learned)

    # Restore some frequency mass before compressing the edge counts.
    # A smaller multiplier inside log1p reduces the jump from zero to a
    # single weak edge. Keep distinct views so corroboration still matters.
    scale = torch.exp(0.24 * (p - (2.6 if music else 2.0)))
    graph = torch.log1p(0.64 * scale * torch.expm1(g))
    ordered = torch.log1p(0.17 * scale * torch.expm1(a))
    other = torch.log1p(0.15 * scale * (
        torch.expm1(b) + 1.1 * torch.expm1(s) + 0.68 * torch.expm1(r)
    ))
    links = 1.46 * graph + 0.93 * ordered + 0.47 * other
    return (links + (0.48 if music else 0.71) * p
            + 0.94 * text + attrs + 0.85 * learned)
