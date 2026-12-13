import torch


def score(trial, domain, family, f):
    music = domain == "music"
    z = f["neural"]
    z = (z - z.mean(1, keepdim=True)) / z.std(1, keepdim=True).clamp_min(0.05)
    model = (0.36 if family == "gr" else 0.17) * z
    p, g = f["pop"], f["graph"]
    d = 0.61 * f["forward"] + 0.39 * f["recent"]
    r, s = f["reverse"], f["same_day"]
    t = 0.52 * f["title_c"] + 0.30 * f["title"] + 0.18 * f["decay"]
    if music:
        content = 3.0*t + 1.15*f["desc_c"] + 0.5*f["brand"] + 0.8*f["category"]
    else:
        content = 1.8*t + 0.75*f["desc_c"] + f["brand"] + 0.45*f["category"]
    if trial == 4:
        return model + 0.81*p + 0.72*d + 0.31*r + 0.21*s + 1.09*g + content
    if trial == 5:
        # Pool edge counts before taking logs to reward coverage from any edge type.
        pool = 0.52*torch.expm1(d) + 0.29*torch.expm1(r) + 0.19*torch.expm1(s)
        edges = 1.06*torch.log1p(pool) + 0.99*g
        return 0.50*model + 0.63*p + edges + 0.86*content
    # Favor repeated shared-reviewer support and allow more contribution from the network.
    return 1.28*model + 0.51*p + 0.56*d + 0.14*r + 0.21*s + 1.51*g + 0.84*content
