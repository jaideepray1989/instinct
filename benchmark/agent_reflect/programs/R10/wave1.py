import torch


def score(trial, domain, family, f):
    music = domain == "music"
    if trial == 1:
        return f["base"] + (1.6 if music else 2.0) * f["desc_c"]

    # Fix the scale of the learned term relative to each candidate list.
    z = f["neural"] - f["neural"].mean(1, keepdim=True)
    z = (z / z.square().mean(1, keepdim=True).clamp_min(1.e-6).sqrt()).clamp(-3, 3)
    # Mix the overlapping pair counts before taking logarithms. A shorter
    # window emphasizes the latest interests in the forward direction.
    pairs = (.62 * f["forward"].expm1() + .23 * f["recent"].expm1()
             + .15 * f["reverse"].expm1())
    if trial == 2:
        # Discounts weak single observations and offsets the denominator
        # of the normalized pairs with an explicit popularity prior.
        affinity = (.50 * pairs).log1p() + .27 * f["graph"]
        semantic = 3.7 * f["title"] + 1.2 * f["title_c"] + 1.5 * f["desc_c"]
        return (.32 * z + 1.25 * affinity + semantic + .80 * f["pop"]
                + (.55 if music else .35) * f["category"])

    # Explore a stronger collaborative signal with less popularity bias.
    affinity = (pairs + .50 * f["graph"].expm1()).log1p()
    semantic = 2.6 * f["title"] + 1.2 * f["decay"] + .8 * f["title_c"]
    return (.32 * z + 1.75 * affinity + semantic + f["desc_c"]
            + .09 * f["pop"])
