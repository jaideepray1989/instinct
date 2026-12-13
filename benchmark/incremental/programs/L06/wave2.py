import torch


def score(trial, domain, family, f):
    n = f["neural"]
    z = (n - n.mean(1, keepdim=True)) / n.std(1, keepdim=True).clamp_min(.05)
    z = 4 * torch.tanh(z / 4)
    p = f["pop"]
    a, b = f["forward"], f["recent"]
    r, s, g = f["reverse"], f["same_day"], f["graph"]
    t, c, d = f["title"], f["title_c"], f["desc_c"]
    h, k = f["brand"], f["category"]
    if domain == "instruments":
        if trial == 4:
            # Focus on the broad graph and reduce reliance on the neural prior.
            return (2.05 * g + .31 * a + .17 * b + .10 * r + .15 * s
                    + .16 * z + .99 * p + .6 * t + 1.95 * c + .9 * d
                    + .77 * h + .35 * k)
        if trial == 5:
            # Stronger count prior, with less additional weight on text.
            return (1.3 * g + .55 * a + .28 * b + .14 * r + .12 * s
                    + .18 * z + 1.21 * p + .4 * t + 1.2 * c + .58 * d
                    + .7 * h + .3 * k)
        # Mix edges on their count scale, allowing a strong single cue.
        pooled = torch.log1p(.6 * torch.expm1(g) + .16 * torch.expm1(a)
                             + .105 * torch.expm1(b) + .06 * torch.expm1(r)
                             + .075 * torch.expm1(s))
        return (1.68 * pooled + .40 * g + .25 * z + .90 * p + .7 * t
                + 1.75 * c + .8 * d + .7 * h + .2 * k)
    if trial == 4:
        # Test whether the graph alone can carry most of the weight.
        return (2.15 * g + .29 * a + .13 * b + .14 * r + .14 * s
                + .18 * z + .57 * p + .45 * t + 1.4 * c + .52 * d + .25 * h + .17 * k)
    if trial == 5:
        # Keep the direction of review order, weaken the frequency prior.
        return (1.08 * g + 1.03 * a + .55 * b + .12 * r + .13 * s
                + .22 * z + .31 * p + 1.35 * t + 2.3 * c + .9 * d + .25 * h + .24 * k)
    # A mix of directional evidence and co-reviews on a common count scale.
    pooled = torch.log1p(.5 * torch.expm1(g) + .25 * torch.expm1(a)
                         + .13 * torch.expm1(b) + .07 * torch.expm1(r)
                         + .05 * torch.expm1(s))
    return (1.68 * pooled + .65 * g + .22 * z + .60 * p + .9 * t
            + 2.35 * c + .8 * d + .35 * h + .25 * k)
