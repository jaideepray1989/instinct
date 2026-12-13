import torch


def score(trial, domain, family, f):
    z = f["neural"]
    z = ((z - z.mean(1, keepdim=True)) / z.std(1, keepdim=True).clamp_min(1.e-4)).clamp(-4, 4)
    a = f["forward"]
    r = f["recent"]
    b = f["reverse"]
    g = f["graph"]
    s = f["same_day"]
    t = .40 * f["title"] + .45 * f["title_c"] + .15 * f["decay"]
    d = f["desc_c"]
    c = f["category"]
    h = f["brand"]
    p = f["pop"]
    if domain == "music":
        content = 2.5 * t + 3.2 * d + 1.6 * c + 1.1 * h
    else:
        content = 3.1 * t + 1.3 * d + 1.1 * c + 1.7 * h

    if trial == 4:
        # Shared reviewers, without giving extra credit for review order.
        return g + .21 * p + .055 * z + (.12 if domain == "music" else .27) * content
    if trial == 5:
        # Pool support across dates on the original count scale.
        pooled = torch.log1p(torch.expm1(a) + torch.expm1(b) + torch.expm1(s))
        return 1.2 * g + .47 * pooled + .08 * r + .67 * p + .095 * z + (.25 if domain == "music" else .55) * content
    # Favor short directed transitions, with modest background graph evidence.
    return .76 * g + .55 * a + .52 * r + .19 * b + .23 * s + .56 * p + .12 * z + (.31 if domain == "music" else .63) * content
