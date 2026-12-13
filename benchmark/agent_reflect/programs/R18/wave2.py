import torch

def score(trial, domain, family, f):
    music = domain == "music"
    n = f["neural"]
    z = (n-n.mean(1,keepdim=True))/n.std(1,keepdim=True).clamp_min(.2)
    pop = f["pop"]
    g = f["graph"]
    a, b, c, r = f["forward"], f["reverse"], f["same_day"], f["recent"]
    mx = torch.maximum(a,torch.maximum(b,c))
    txt = (1.55*f["title"] + 1.4*f["title_c"] + .85*f["decay"]
           + .65*f["desc"] + 1.15*f["desc_c"])
    meta = .75*f["category"] + (1.0 if music else 1.6)*f["brand"]
    # Preserve more of the starter's SLM contribution on Instruments.
    learned = .72*n if not music and family == "slm" else .16*z
    if trial == 4:
        links = .85*mx + .51*a + .37*b + .41*c + .23*r + 1.28*g
        if music:
            return learned + links + .76*pop + .87*txt + .8*meta
        return learned + links + .58*pop + .48*txt + .85*meta
    if trial == 5:
        # Emphasize inverse-degree-weighted support and use direction as a tiebreaker.
        return (.095*z + 2.85*g + .67*mx + .32*a + .21*r + .17*b + .2*c
                + .78*pop + (.6 if music else .36)*txt + .53*meta)
    # Pool normalized pair counts before taking logs. Weight the latest three
    # more, with a backup for candidates linked only in the opposite direction.
    edges = torch.log1p(.87*torch.expm1(a) + .58*torch.expm1(b)
                        + .82*torch.expm1(c) + .52*torch.expm1(r))
    if music:
        return .12*z + 1.78*edges + 1.55*g + 1.06*pop + 1.02*txt + meta
    return (.88*n + 1.95*edges + 1.15*g + .43*pop + 3.8*f["title"]
            + .88*f["title_c"] + .4*meta)
