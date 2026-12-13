import torch


def score(trial, domain, family, f):
    x = f["neural"]
    n = ((x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-5)).clamp(-4., 4.)
    a, r = f["forward"].expm1(), f["recent"].expm1()
    b, s, g = f["reverse"].expm1(), f["same_day"].expm1(), f["graph"].expm1()
    t = .48*f["title_c"] + .24*f["title"] + .28*f["decay"]
    d, c, h, p = f["desc_c"], f["category"], f["brand"], f["pop"]
    if domain == "music":
        if trial == 4:
            # Reduce marginal item frequency. Keep a small text prior.
            edges = torch.log1p(4.3*g + .67*a + .35*r + .32*b + .22*s)
            return edges + .78*t + 1.03*d + .38*c + .54*h + .09*p + .045*n
        if trial == 5:
            # Let almost all the within-neighborhood ranking come from shared reviewers.
            edges = torch.log1p(9.*g + .2*a + .17*r)
            return edges + .36*t + .55*d + .24*c + .35*h + .02*p + .038*n
        # Lower the relative weight of same-date associations and stress the ordered edges.
        edges = torch.log1p(1.85*g + 1.15*a + .62*r + .23*b + .095*s)
        return edges + 1.02*t + 1.28*d + .59*c + .65*h + .29*p + .125*n
    if trial == 4:
        edges = torch.log1p(2.3*g + .57*a + .58*r + .28*b + .23*s)
        title = .35*f["title_c"] + .65*f["decay"]
        return edges + 2.05*title + 1.12*d + .63*c + 1.8*h + .60*p + .12*n
    if trial == 5:
        edges = torch.log1p(4.8*g + .42*a + .35*r + .22*b + .28*s)
        return edges + 1.55*t + .92*d + .48*c + 1.13*h + .78*p + .17*n
    # Distinguish several weak signals from a single strong semantic match.
    edges = torch.log1p(.5*a + .2*r + .63*b + .56*s + 1.85*g)
    return edges + 2.35*t.clamp(max=.62) + 1.5*d.clamp(max=.52) + .5*c + 1.18*h + .5*p + .23*n
