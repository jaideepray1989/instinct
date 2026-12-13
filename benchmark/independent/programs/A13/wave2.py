import torch


def score(trial, domain, family, f):
    music = domain == "music"
    n = f["neural"]
    z = (n - n.mean(1, keepdim=True)) / n.std(
        1, keepdim=True, unbiased=False).clamp_min(0.02)
    learned = 2.5 * torch.tanh(z / 2.5)
    p = f["pop"]
    count = torch.expm1(p)
    a, r, b = f["forward"], f["recent"], f["reverse"]
    g, s = f["graph"], f["same_day"]
    t, c, d = f["title"], f["title_c"], f["desc_c"]
    h, k = f["brand"], f["category"]

    if trial == 4:
        # Offset the implicit popularity discount from geometric normalization.
        if music:
            links = 2.0*a + 1.25*g + 0.48*b + 0.38*s + 0.5*r
            content = 4.5*t + 1.4*c + 1.8*d + 1.6*h + 0.45*k
            return links + content + 1.34*p + 0.45*n + 0.12*learned
        pool = (0.65*torch.expm1(a) + 0.42*torch.expm1(r)
                + 0.43*torch.expm1(b) + 0.34*torch.expm1(s)
                + 3.6*torch.expm1(g))
        links = torch.log1p(pool * (count + 0.5) / (count + 3.0))
        content = 1.15*t + 1.1*c + 0.95*d + 0.65*h + 0.7*k
        return 1.58*links + 1.16*p + content + 0.16*learned

    if trial == 5:
        # Prefer independent reviewers. A prolific reviewer's edges have
        # less weight in the shared-reviewer graph than in transition counts.
        affinity = torch.log1p(4.0 * torch.expm1(g) * (count+1)/(count+4))
        links = 0.65*a + 0.24*r + 0.30*b + 0.20*s
        if music:
            content = 2.4*t + 1.8*c + 2.15*d + 1.2*h + 0.42*k
            return (2.55*affinity + links + 1.0*p + content
                    + 0.27*learned)
        content = 0.8*t + 0.9*c + 0.65*d + 0.5*h + 0.46*k
        return 1.8*affinity + 0.38*links + 0.94*p + content + 0.17*learned

    # Use directional edges for the main vote and broad reviewer affinity
    # as corroboration. Keep the overlapping short and long windows pooled.
    directional = (0.82*torch.expm1(a) + 0.48*torch.expm1(r)
                   + 0.12*torch.expm1(b) + 0.10*torch.expm1(s))
    reliability = (count + 1.0) / (count + 5.0)
    links = torch.log1p(reliability * directional)
    if music:
        content = (3.1*t + 1.2*f["decay"] + 1.5*c + 2.0*d
                   + 1.6*h + 0.5*k)
        return 2.6*links + 1.85*g + 0.64*p + content + 0.35*learned
    content = 1.25*t + 1.35*c + 1.1*d + 0.82*h + 0.95*k
    return 1.36*links + 1.2*g + 0.88*p + content + 0.2*learned
