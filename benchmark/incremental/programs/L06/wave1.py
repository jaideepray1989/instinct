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
    if trial == 1:
        # Retain directed residual and test a shorter window alongside it.
        return (.72 * n + 1.13 * a + .61 * b + .25 * g + .12 * r
                + 2.1 * t + 2 * c + .85 * d + .65 * h + .4 * k + .4 * p)
    if trial == 2:
        # Broader shared-review evidence. Mild neural and popularity priors.
        context = 1.45 * g + .52 * a + .22 * b + .22 * r + .20 * s
        return (context + .42 * z + .76 * p + .8 * t + 1.7 * c
                + .7 * d + .55 * h + .3 * k)
    # Popularity prior with text and brand relevance even on unseen pairs.
    context = .55 * g + .33 * a + .28 * b + .1 * r + .12 * s
    content = 2.65 * c + 1.6 * t + 1.4 * d + 1.35 * f["decay"] + 1.3 * h + .75 * k
    return context + content + .27 * z + 1.02 * p
