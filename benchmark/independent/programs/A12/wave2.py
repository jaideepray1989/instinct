import torch


def score(trial, domain, family, f):
    n = f["neural"]
    z = (n - n.mean(1, keepdim=True)) / n.std(1, keepdim=True).clamp_min(0.001)
    z = z.clamp(-4, 4)
    p = f["pop"]
    a, r, b = f["forward"], f["recent"], f["reverse"]
    g, s = f["graph"], f["same_day"]
    t, tc, d = f["title"], f["title_c"], f["desc_c"]
    c, h = f["category"], f["brand"]
    u = f["decay"]

    if domain == "instruments":
        learned = {"gr": 0.11, "slm": 0.27, "dnn": 0.16}[family] * z
        if trial == 4:
            # Give common accessories a higher prior even with strong links.
            edge = 0.45*a + 0.20*r + 0.14*b + 0.12*s + 0.90*g
            text = 0.66*tc + 0.6*d + 0.45*t + 0.22*u
            return learned + 1.13*p + edge + text + 0.34*c + 0.65*h
        if trial == 5:
            # Downweight broad reviewer histories. Smooth sparse links
            # with a background that grows with the catalog count.
            scale = torch.sqrt(3.0 / f["length"].clamp_min(1))
            paired = 0.48*a.expm1() + 0.29*r.expm1() + 0.16*b.expm1() + 0.07*s.expm1()
            mass = 0.14*paired + 1.55*g.expm1()
            edge = torch.log1p(scale * mass * torch.exp(0.45*(2.5-p)))
            return (1.3*learned + 1.21*p + edge + 0.35*tc + 0.38*d
                    + 0.25*t + 0.16*c + 0.44*h)
        # Test whether the direction of the transition is informative
        # for the next purchase beyond brand and product similarity.
        trans = torch.log1p(0.66*a.expm1() + 0.34*r.expm1())
        text = 1.04*tc + 0.72*d + 0.54*t + 0.35*u
        return (learned + 0.89*p + 0.77*trans + 0.12*b + 0.20*s
                + 0.55*g + text + 0.57*c + 1.1*h)

    learned = {"gr": 0.17, "slm": 0.06, "dnn": 0.07}[family] * z
    if trial == 4:
        # Use separate directed links to distinguish repeated evidence
        # across time windows from a single co-review.
        edge = 2.05*g + 0.69*a + 0.32*r + 0.26*b + 0.17*s
        text = 2.35*tc + 1.68*d + 0.60*t + 0.93*u
        return learned + 0.54*p + edge + text + 1.26*c + 1.35*h
    if trial == 5:
        # Test reviewer overlap as the main signal. Links through a
        # reviewer with a very large discography carry less weight.
        edge = 3.0*g + 0.41*a + 0.18*r + 0.09*b + 0.06*s
        text = 1.4*tc + 0.98*d + 0.72*u
        return learned + 0.29*p + edge + text + 0.86*c + 0.8*h
    # Let especially close text matches compensate for sparse links.
    pooled = torch.log1p(0.62*a.expm1() + 0.31*b.expm1() + 0.25*s.expm1()
                         + 0.48*r.expm1())
    affinity = 0.55*tc + 0.45*d
    match = affinity.relu() * (c + h).clamp_max(1)
    text = 6.3*affinity + 1.4*u + 1.25*t + 2.7*match + 1.8*affinity.relu().square()
    return learned + 0.33*p + 2.30*g + 0.54*pooled + 0.26*a + text + 1.65*c + 1.7*h
