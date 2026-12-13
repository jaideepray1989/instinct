import torch


def score(trial, domain, family, f):
    music = domain == "music"
    z = f["neural"]
    z = ((z - z.mean(1, keepdim=True)) / z.std(1, keepdim=True).clamp_min(.05)).clamp(-4, 4)
    pop = f["pop"]
    g = f["graph"].expm1()
    fw, rv = f["forward"].expm1(), f["reverse"].expm1()
    day, r = f["same_day"].expm1(), f["recent"].expm1()
    title = .35 * f["title"] + .45 * f["title_c"] + .20 * f["decay"]
    desc = f["desc_c"]
    meta = f["category"] + (0.45 if music else .85) * f["brand"]
    if trial == 1:
        edges = torch.log1p(5*g + .60*fw + .42*rv + .48*day + .32*r)
        content = (1.6*title + 1.4*desc + .85*meta if music else
                   2.15*title + 1.2*desc + .85*meta)
        return 1.42*edges + content + .51*pop + .24*z
    if trial == 2:
        edges = torch.log1p(1.9*g + .75*fw + .18*rv + .24*day + .55*r)
        content = (2.75*title + 2.8*desc + 2.*meta if music else
                   4.3*title + 2.*desc + 1.8*meta)
        return edges + content + .59*pop + .28*z
    edges = 1.55*torch.log1p(2*g) + .32*f["forward"] + .14*f["recent"]
    content = .9*title + .8*desc + .5*meta
    return edges + content + .94*pop + .44*z
