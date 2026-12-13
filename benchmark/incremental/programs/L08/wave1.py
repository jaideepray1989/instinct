import torch


def score(trial, domain, family, f):
    music = domain == "music"
    n = f["neural"]
    n = ((n - n.mean(1, keepdim=True)) / (n.std(1, keepdim=True) + 1e-5)).clamp(-4., 4.)
    a, b = f["forward"].expm1(), f["reverse"].expm1()
    r, s = f["recent"].expm1(), f["same_day"].expm1()
    g = f["graph"].expm1()
    # Pool overlapping edge counts before compression.
    joint = torch.log1p(.45*a + .25*r + .38*b + .33*s + 2.2*g)
    title = .48*f["title_c"] + .24*f["title"] + .28*f["decay"]
    desc = f["desc_c"]
    if music:
        content = 2.55*title + 2.3*desc + .82*f["category"] + 1.35*f["brand"]
    else:
        content = 2.15*title + 1.25*desc + .65*f["category"] + 1.5*f["brand"]
    if trial == 1:
        return joint + content + (.41 if music else .58)*f["pop"] + .17*n
    if trial == 2:
        edges = torch.log1p(6*g + .35*a + .2*r + .15*b + .18*s)
        return edges + .40*content + (.21 if music else .36)*f["pop"] + .085*n
    return .7*joint + 1.38*content + (.78 if music else 1.)*f["pop"] + .26*n
