import torch


def score(trial, domain, family, f):
    music = domain == "music"
    z = f["neural"] - f["neural"].mean(1, keepdim=True)
    z = (z / z.square().mean(1, keepdim=True).clamp_min(1.e-6).sqrt()).clamp(-3, 3)
    forward = f["forward"].expm1()
    recent = f["recent"].expm1()
    reverse = f["reverse"].expm1()
    graph = f["graph"].expm1()
    pairs = .62 * forward + .23 * recent + .15 * reverse
    if trial == 4:
        if music:
            affinity = (pairs + .50 * graph).log1p()
            semantic = 2.6 * f["title"] + 1.2 * f["decay"] + .8 * f["title_c"]
            return (.32 * z + 1.75 * affinity + semantic + 3.2 * f["desc_c"]
                    + .09 * f["pop"])
        affinity = (.50 * pairs).log1p() + .27 * f["graph"]
        semantic = 3.7 * f["title"] + 1.2 * f["title_c"] + 1.5 * f["desc_c"]
        return (.32 * z + 1.25 * affinity + semantic + .80 * f["pop"]
                + 2.0 * f["category"])

    if trial == 5:
        # Give shared reviewers more influence, especially where the
        # forward edges alone would not support a recommendation.
        if music:
            affinity = (.55 * forward + .20 * recent + .25 * reverse
                        + 1.8 * graph + .10 * f["same_day"].expm1()).log1p()
            return (1.65 * affinity + .15 * z + .32 * f["pop"]
                    + 2.1 * f["title"] + 1.0 * f["decay"] + .7 * f["title_c"]
                    + 2.1 * f["desc_c"] + .5 * f["category"])
        affinity = (.25 * pairs + .65 * graph).log1p()
        return (1.15 * affinity + .16 * z + 1.10 * f["pop"]
                + 2.4 * f["title"] + .75 * f["title_c"] + .85 * f["desc_c"]
                + .55 * f["category"] + .45 * f["brand"])

    # Distinguish a strong match on a few edges from a weak match on
    # many edges by mixing recent and longer-term evidence in log space.
    if music:
        related = (.42 * forward + .36 * reverse + .22 * recent
                   + .65 * graph + .22 * f["same_day"].expm1()).log1p()
        return (1.55 * related + .33 * f["recent"] + .24 * f["graph"]
                + .12 * z + .08 * f["pop"] + 1.8 * f["title"]
                + 1.0 * f["title_c"] + 1.8 * f["desc_c"])
    related = (.72 * forward + .18 * recent + .10 * reverse).log1p()
    return (.82 * related + .47 * f["graph"] + .18 * f["recent"]
            + .19 * z + .85 * f["pop"] + 3.4 * f["title"] + 1.8 * f["decay"]
            + 1.2 * f["desc_c"] + .85 * f["category"])
