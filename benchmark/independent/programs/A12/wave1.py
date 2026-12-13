import torch


def score(trial, domain, family, f):
    music = domain == "music"
    n = f["neural"]
    p = f["pop"]
    a, b, r = f["forward"], f["reverse"], f["recent"]
    g, s = f["graph"], f["same_day"]
    t, tc, d = f["title"], f["title_c"], f["desc_c"]
    c, h = f["category"], f["brand"]
    dt = f["decay"] - t

    if trial == 1:
        # Preserve the scale of the learned baseline while sharing the
        # transition weight across estimates with different time windows.
        edges = 1.13 * a + 0.40 * r + 0.28 * b + 0.22 * s + 0.66 * g
        if music:
            text = 2.8 * t + 2.8 * tc + 1.9 * d + 1.2 * dt
            meta = 1.45 * c + 1.35 * h
        else:
            text = 2.15 * t + 1.45 * tc + 1.15 * d + 0.7 * dt
            meta = 0.75 * c + 1.35 * h
        return 0.77 * n + 0.67 * p + edges + text + meta

    zn = (n - n.mean(1, keepdim=True)) / n.std(1, keepdim=True).clamp_min(0.001)
    zn = zn.clamp(-4, 4)
    if trial == 2:
        # Smoothing is stronger for longer histories, which give more
        # opportunities for a chance link. Retain direction asymmetry.
        mass = (0.46 * a.expm1() + 0.20 * r.expm1() + 0.20 * b.expm1()
                + 0.14 * s.expm1() + 2.0 * g.expm1())
        strength = (3.0 / f["length"].clamp_min(1)) ** 0.5
        expected = torch.exp(0.32 * (p - 2.5))
        edges = torch.log1p((0.83 if music else 0.38) * strength * mass / expected)
        if music:
            content = 1.7 * tc + 1.4 * d + 1.0 * t + 0.85 * c + 0.9 * h
        else:
            content = 0.75 * tc + 0.65 * d + 0.5 * t + 0.40 * c + 0.62 * h
        weight = {"gr": 0.14, "slm": 0.19, "dnn": 0.18}[family]
        return 0.94 * p + weight * zn + edges + content

    # Prefer evidence from low-degree reviewers. The pooled transition
    # term can also recover links made outside the short recent window.
    links = torch.log1p(0.55 * a.expm1() + 0.30 * b.expm1()
                        + 0.34 * s.expm1() + 0.43 * r.expm1())
    edges = 1.78 * g + 0.65 * links + 0.17 * r
    affinity = 0.62 * tc + 0.38 * d
    agreement = affinity.relu() * (c + h).clamp_max(1)
    if music:
        content = 5.4 * affinity + 1.8 * (t + dt) + 1.4 * c + 1.7 * h + 2.2 * agreement
    else:
        content = 2.6 * affinity + 1.1 * (t + dt) + 0.65 * c + 1.0 * h + 1.4 * agreement
    return 0.45 * p + 0.18 * zn + edges + content
