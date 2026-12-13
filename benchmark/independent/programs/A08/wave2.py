import torch


def score(trial, domain, family, f):
    raw = f["neural"]
    z = raw - raw.mean(1, keepdim=True)
    sd = z.square().mean(1, keepdim=True).clamp_min(0.01).sqrt()
    neural = 3.0 * torch.tanh(z / (3.0 * sd))
    music = domain == "music"
    if music:
        learned = {"gr": 0.18, "slm": 0.17, "dnn": 0.12}[family] * neural
        affinity = (1.75 * f["title_c"] + 0.90 * f["desc_c"] +
                    0.75 * f["title"] + 1.10 * f["category"] + 1.05 * f["brand"])
    else:
        learned = {"gr": 0.085, "slm": 0.19, "dnn": 0.23}[family] * neural
        affinity = (1.62 * f["title_c"] + 0.89 * f["desc_c"] +
                    0.65 * f["title"] + 1.00 * f["category"] + 1.04 * f["brand"])

    p = f["pop"]
    g, s = f["graph"], f["same_day"]
    a, b, c = f["forward"], f["recent"], f["reverse"]

    if trial == 4:
        # Give co-reviewers more influence when ordering data are sparse.
        if music:
            collab = 2.50 * g + 0.47 * a + 0.23 * b + 0.25 * c + 0.19 * s
            return learned + 0.66 * p + collab + affinity
        links = (4.6 * g.expm1() + 0.41 * a.expm1() + 0.19 * b.expm1() +
                 0.22 * c.expm1() + 0.12 * s.expm1())
        evidence = links * torch.exp(0.32 * (p - 2.0))
        return (learned + 0.76 * p + 1.62 * torch.log1p(0.18 * evidence) +
                (0.85 + 0.41 * evidence / (evidence + 14.0)) * affinity)

    if trial == 5:
        # A frequent candidate needs more support to give the same lift.
        # Use an additive mixture in count space to discount redundant edges.
        transitions = 0.54 * a.expm1() + 0.24 * b.expm1() + 0.33 * c.expm1()
        edges = 5.8 * g.expm1() + transitions + 0.37 * s.expm1()
        lift = edges * torch.exp(-0.28 * (p - 2.0))
        # Preserve the largest title matches even on graph-supported candidates.
        strong = (f["title_c"] - 0.46).clamp_min(0)
        if music:
            return (learned + 0.79 * p + 1.86 * torch.log1p(0.29 * lift) +
                    0.31 * a + 0.20 * c + 0.78 * affinity + 1.85 * strong)
        return (learned + 1.15 * p + 1.58 * torch.log1p(0.14 * lift) +
                0.91 * affinity + 1.25 * strong)

    # Test a directional forecast with no separate same-date term.
    if music:
        ordered = 0.78 * a + 0.44 * b + 0.16 * c + 1.19 * g
        return learned + 0.52 * p + ordered + 1.07 * affinity
    links = (0.66 * a.expm1() + 0.47 * b.expm1() +
             0.11 * c.expm1() + 2.15 * g.expm1())
    evidence = links * torch.exp(0.29 * (p - 2.0))
    return (learned + 0.53 * p + 1.82 * torch.log1p(0.22 * evidence) +
            (0.85 + 0.55 * evidence / (evidence + 14.0)) * affinity)
