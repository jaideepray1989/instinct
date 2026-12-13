import torch


def score(trial, domain, family, f):
    music = domain == "music"
    if trial == 1:
        # Keep the original directed count and neural calibration.
        return (f["base"] + 3.0*f["desc_c"] + 1.5*f["category"]
                + (0.3 if music else 0.8)*f["brand"])

    # Pool evidence on the count scale before taking the log, so that a
    # pair seen in several overlapping windows is not counted repeatedly.
    counts = (0.50*torch.expm1(f["forward"]) + 0.18*torch.expm1(f["recent"])
              + 0.17*torch.expm1(f["reverse"]) + 0.15*torch.expm1(f["graph"]))
    links = torch.log1p(counts)
    if trial == 2:
        return (0.50*f["neural"] + 1.45*links + 0.85*f["pop"]
                + 2.8*f["title_c"] + 1.8*f["decay"] + 2.4*f["desc_c"]
                + 1.5*f["category"] + 0.55*f["brand"])

    # Allow description and title affinity to retrieve sparse/new products.
    return (0.45*f["neural"] + 0.85*links - 0.15*f["pop"]
            + 4.2*f["title_c"] + 2.5*f["title"] + 4.0*f["desc_c"]
            + 2.1*f["category"] + (0.4 if music else 1.2)*f["brand"])
