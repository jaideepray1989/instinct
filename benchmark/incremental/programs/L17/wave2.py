import torch


def score(trial, domain, family, f):
    n = f["neural"]
    p = f["pop"]
    fw, rv, g = f["forward"], f["reverse"], f["graph"]
    music = domain == "music"
    title = 0.55 * f["title_c"] + 0.35 * f["title"] + 0.10 * f["decay"]
    text = (3.3 if music else 2.4) * title + (2.3 if music else 1.8) * f["desc_c"]
    attrs = (0.8 if music else 0.55) * f["category"] + (1.3 if music else 0.55) * f["brand"]

    if trial == 4:
        # Interpolate toward the strongest directed models for each catalog.
        if music:
            return (0.30 * n + 0.42 * p + 0.67 * fw + 0.07 * f["recent"]
                    + 0.30 * g + 0.07 * rv + 0.78 * text + 0.50 * attrs)
        return (0.26 * n + 0.74 * p + 0.29 * fw + 0.19 * rv
                + 0.66 * g + 0.82 * text + 0.80 * attrs)

    if trial == 5:
        # Pool the raw overlap strengths before applying one logarithm.
        # Weaken isolated links relative to candidates with multiple links.
        mass = (fw.expm1() + (0.50 if music else 0.85) * rv.expm1()
                + 0.30 * f["recent"].expm1() + 3.5 * g.expm1())
        support = torch.log1p((0.17 if music else 0.09) * mass)
        return (0.26 * n + (0.70 if music else 0.85) * p
                + 1.75 * support + 0.95 * text + 0.75 * attrs)

    # Measure how well the degree-weighted graph works with little directional evidence.
    return (0.12 * n + (0.50 if music else 0.65) * p
            + 1.18 * g + 0.13 * fw + 0.07 * rv + 0.64 * text + 0.50 * attrs)
