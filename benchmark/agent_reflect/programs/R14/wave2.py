import torch


def score(trial, domain, family, f):
    music = domain == "music"
    z = f["neural"]
    z = ((z - z.mean(1, keepdim=True)) / z.std(1, keepdim=True).clamp_min(.05)).clamp(-4, 4)
    pop = f["pop"]
    g = f["graph"].expm1()
    fw, rv = f["forward"].expm1(), f["reverse"].expm1()
    day, r = f["same_day"].expm1(), f["recent"].expm1()
    title = .35*f["title"] + .45*f["title_c"] + .20*f["decay"]
    desc = f["desc_c"]
    meta = f["category"] + (.45 if music else .85)*f["brand"]
    content = (1.6*title + 1.4*desc + .85*meta if music else
               2.15*title + 1.2*desc + .85*meta)
    if trial == 4:
        edges = torch.log1p(5*g + .60*fw + .42*rv + .48*day + .32*r)
        return 1.42*edges + content + (.32 if music else .87)*pop + .09*z
    if trial == 5:
        # Back off to broad reviewer similarity for pairs with no recent transition.
        links = torch.log1p(3*g + .82*fw + .15*rv + .23*day + .73*r)
        if music:
            return 1.38*links + .53*f["graph"] + .68*content + .56*pop + .11*z
        return 1.27*links + .48*f["graph"] + .64*content + .78*pop + .29*z
    # When co-review data are thin, use more text and category evidence.
    broad = torch.log1p(6*g + .19*fw + .17*rv + .33*day + .10*r)
    fallback = 1.0 / (1.0 + g)
    if music:
        return 1.62*broad + (.45 + .74*fallback)*content + .56*pop + .12*z
    return 1.38*broad + (.75 + .82*fallback)*content + .71*pop + .17*z
