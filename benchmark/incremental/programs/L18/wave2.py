import torch

def score(trial, domain, family, f):
    neural = f["neural"]
    z = ((neural - neural.mean(1, keepdim=True))
         / neural.std(1, keepdim=True).clamp_min(0.05)).clamp(-4, 4)
    ins = domain == "instruments"
    if trial == 4:
        # Give frequent items more credit, especially for accessories.
        text = 1.7 * f["title_c"] + 2.1 * f["desc_c"] + 0.8 * f["decay"]
        edge = (1.15 * f["forward"] + 0.35 * f["recent"]
                + 0.3 * f["reverse"] + 1.15 * f["graph"])
        return (0.3 * z + edge + text + (2.1 if ins else 1.55) * f["pop"]
                + 0.45 * f["category"] + 0.3 * f["brand"])
    if trial == 5:
        # Let the reviewer graph capture related items in either order.
        edge = 0.45 * f["forward"] + 0.2 * f["recent"] + 2.4 * f["graph"]
        text = (1.6 * f["title_c"] + 1.0 * f["title"]
                + (2.25 if ins else 3.3) * f["desc_c"])
        return (0.17 * z + edge + text + (1.5 if ins else 0.85) * f["pop"]
                + 0.55 * f["category"] + 0.5 * f["brand"])
    # Test stronger product similarity while keeping a positive item prior.
    edge = (1.2 * f["forward"] + 0.3 * f["recent"]
            + 0.45 * f["reverse"] + 0.85 * f["graph"])
    text = (2.5 * f["title_c"] + 1.25 * f["title"]
            + 1.25 * f["decay"] + (3.4 if ins else 4.6) * f["desc_c"])
    weight = 0.42 if family == "gr" or (ins and family == "slm") else 0.21
    return (weight * z + edge + text + (1.55 if ins else 0.94) * f["pop"]
            + 1.0 * f["category"] + 0.85 * f["brand"])
