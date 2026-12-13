import torch


def score(trial, domain, family, f):
    n = f["neural"]
    z = ((n - n.mean(1, keepdim=True)) /
         n.std(1, keepdim=True).clamp_min(0.001)).clamp(-4, 4)
    p = f["pop"]
    a, r, b = f["forward"], f["recent"], f["reverse"]
    g, s = f["graph"], f["same_day"]
    t, tc, d = f["title"], f["title_c"], f["desc_c"]
    c, h = f["category"], f["brand"]
    decay = f["decay"]

    if domain == "instruments":
        nz = {"gr": 0.14, "slm": 0.24, "dnn": 0.17}[family] * z
        if trial == 4:
            # Rely more on the prior when a link is weak. Simultaneous
            # reviews can still contribute through the reviewer graph.
            mass = (0.52 * a.expm1() + 0.24 * r.expm1()
                    + 0.24 * b.expm1() + 1.65 * g.expm1())
            scale = (3.0 / f["length"].clamp_min(1)).sqrt()
            edges = torch.log1p(0.24 * scale * mass * torch.exp(0.24 * (2.5 - p)))
            content = 0.84 * tc + 0.67 * d + 0.56 * t + 0.40 * c + 0.69 * h
            return 1.05 * p + nz + edges + content

        if trial == 5:
            # Separate log counts reward links seen across different windows.
            edges = 0.62 * a + 0.21 * r + 0.17 * b + 0.17 * s + 0.57 * g
            content = 1.2 * t + 1.08 * tc + 0.83 * d + 0.49 * c + 0.98 * h
            return 1.02 * p + 1.42 * nz + edges + content

        # Shared reviewers and brand matches can connect complementary
        # products even when the full category paths differ.
        pairs = torch.log1p(0.6 * a.expm1() + 0.4 * b.expm1() + 0.45 * s.expm1())
        edges = 0.91 * g + 0.32 * pairs + 0.14 * r
        content = 1.48 * tc + 1.04 * d + 0.5 * t + 0.51 * decay + 0.29 * c + 1.52 * h
        return 0.84 * p + 0.86 * nz + edges + content

    agreement = (0.62 * tc + 0.38 * d).relu() * (c + h).clamp_max(1)
    if trial == 4:
        # Preserve graph support while restoring emphasis on ordered links.
        edges = 1.41 * g + 0.73 * a + 0.36 * r + 0.21 * b + 0.2 * s
        content = (2.85 * tc + 1.93 * d + 1.14 * t + 0.94 * decay
                   + 1.4 * c + 1.68 * h + 1.21 * agreement)
        return 0.56 * p + 0.20 * z + edges + content

    links = torch.log1p(0.55 * a.expm1() + 0.30 * b.expm1()
                        + 0.34 * s.expm1() + 0.43 * r.expm1())
    if trial == 5:
        # Push the reviewer graph further. Avoid counting every window
        # as an independent observation for a shared reviewer.
        edges = 2.62 * g + 0.46 * links + 0.18 * r
        content = (2.46 * tc + 1.65 * d + 1.36 * decay
                   + 1.21 * c + 1.64 * h + 1.65 * agreement)
        return 0.42 * p + 0.13 * z + edges + content

    # Emphasize exceptionally close text matches. Retain the graph as
    # support for candidates with incomplete metadata.
    affinity = 0.54 * tc + 0.46 * d
    text = 4.85 * affinity + 4.2 * affinity.relu().square() + 1.68 * decay
    meta = 1.55 * c + 2.15 * h + 2.50 * agreement
    edges = 1.67 * g + 0.58 * links + 0.26 * r
    return 0.28 * p + 0.15 * z + edges + text + meta
