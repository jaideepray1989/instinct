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

    if trial == 1:
        # Combine all co-review edges with a modest reward for directional support.
        return .22 * z + .58 * p + 1.1 * g + .28 * a + .13 * r + .14 * b + .14 * s + content
    if trial == 2:
        # Give textual and categorical agreement more weight on sparse catalogs.
        return .16 * z + .74 * p + .65 * g + .15 * r + .14 * a + .08 * s + 1.65 * content
    # Emphasize co-review frequency and the most recent transitions.
    return .26 * z + .72 * p + 1.75 * g + .34 * a + .29 * r + .18 * b + .20 * s + .37 * content
