import torch


def score(trial, domain, family, f):
    n, p, a = f["neural"], f["pop"], f["forward"]
    c, d = f["category"], f["desc_c"]
    if domain == "instruments":
        # Probe increasing emphasis on catalog frequency around trial 2.
        e = torch.log1p(0.50*torch.expm1(a) + 0.18*torch.expm1(f["recent"])
                        + 0.17*torch.expm1(f["reverse"])
                        + 0.15*torch.expm1(f["graph"]))
        t = 2.8*f["title_c"] + 1.8*f["decay"]
        if trial == 4:
            return (0.5*n + 1.45*e + 1.55*p + t + 2.4*d
                    + 1.5*c + 0.55*f["brand"])
        if trial == 5:
            return (0.95*n + a + 0.45*e + 1.07*p + 3.6*f["title"]
                    + 2.7*d + 1.3*c + 0.45*f["brand"])
        return (0.32*n + 1.05*e + 2.45*p + 0.7*t + 1.7*d + c)

    # Retain directed reviews and the original title centroid for music.
    if trial == 4:
        return (n + 2*a + 0.75*p + 5*f["title"] + 4.5*d
                + 1.8*c + 0.3*f["brand"])
    if trial == 5:
        return (1.55*n + 1.7*a + 0.35*f["recent"] + 0.38*p
                + 4.2*f["title"] + 3.6*d + 1.7*c)
    # Give a small amount of mass to related pairs in the opposite order.
    pooled = torch.log1p(0.75*torch.expm1(a) + 0.15*torch.expm1(f["reverse"])
                         + 0.10*torch.expm1(f["graph"]))
    return (0.8*n + 2.65*pooled + 0.85*p + 4.5*f["title"]
            + 3.8*d + 2.5*c)
