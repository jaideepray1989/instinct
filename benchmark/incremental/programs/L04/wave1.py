import torch


def score(trial, domain, family, f):
    if trial == 1:
        return (f["base"] + 3.0 * f["desc_c"]
                + 1.2 * f["category"] + 0.6 * f["brand"])

    if trial == 2:
        # Pool overlapping reviewer links before log compression.
        pooled = torch.log1p(torch.expm1(f["forward"])
                             + 0.5 * torch.expm1(f["recent"])
                             + 0.45 * torch.expm1(f["reverse"])
                             + 2.0 * torch.expm1(f["graph"])
                             + 0.05 * torch.expm1(f["same_day"]))
        return (0.35 * f["neural"] + 1.8 * pooled + 0.7 * f["pop"]
                + 2.3 * f["title"] + 1.6 * f["title_c"]
                + 2.5 * f["desc_c"] + 0.9 * f["category"]
                + 0.5 * f["brand"])

    return (0.35 * f["neural"] + 0.7 * f["forward"]
            + 0.25 * f["recent"] + 0.85 * f["pop"]
            + 2.0 * f["title"] + 3.0 * f["title_c"]
            + 2.5 * f["decay"] + 4.5 * f["desc_c"]
            + 1.25 * f["category"] + 0.8 * f["brand"])
