import torch


def score(trial, domain, family, f):
    z = f["neural"]
    z = (z - z.mean(1, keepdim=True)) / z.std(1, keepdim=True).clamp_min(0.05)
    z = 4.0 * torch.tanh(z / 4.0)
    fw, rc, rv = f["forward"].expm1(), f["recent"].expm1(), f["reverse"].expm1()
    g, sd = f["graph"].expm1(), f["same_day"].expm1()
    p, t, d = f["pop"], f["title"], f["desc_c"]
    if domain == "music":
        if trial == 4:
            # Make collaborative links the main evidence for artist affinity.
            mass = 0.55 * fw + 0.45 * rc + 0.83 * rv + 3.2 * g + 0.2 * sd
            return (0.35 * z + 2.75 * mass.log1p() + 0.83 * p +
                    1.2 * t + 1.65 * d + 0.35 * f["category"])
        if trial == 5:
            # Anchor on the pooled model but emphasize centered descriptions.
            mass = 0.7 * fw + 0.3 * rc + 0.75 * rv + 2.5 * g
            return (0.29 * z + 2.4 * mass.log1p() + 0.18 * f["forward"] +
                    0.4 * p + 1.7 * t + 0.6 * f["decay"] + 3.05 * d +
                    0.55 * f["category"])
        # Give extra credit to pairs observed in both temporal directions.
        mass = 0.7 * fw + 0.3 * rc + 0.73 * rv + 1.6 * g
        return (0.45 * z + 1.35 * mass.log1p() + 0.9 * f["graph"] +
                0.63 * f["forward"] + 0.48 * f["reverse"] +
                0.48 * p + 2.3 * d + 2.05 * t + 0.4 * f["category"])

    if trial == 4:
        # Keep the original learned scale and test a smaller graph correction.
        mass = 0.85 * fw + 0.15 * rc + 0.28 * rv + 0.75 * g
        return (f["neural"] + 1.95 * mass.log1p() + 0.3 * p +
                4.1 * t + 0.9 * f["decay"] + 1.0 * f["category"])
    if trial == 5:
        # Use the product taxonomy and recent preference, with less reliance on descriptions.
        mass = 0.45 * fw + 0.55 * rc + 0.55 * rv + 1.4 * g
        learned = f["neural"] if family == "slm" else 0.48 * z
        return (learned + 2.2 * mass.log1p() + 0.48 * p + 2.55 * t +
                1.2 * f["decay"] + 0.6 * d + 1.95 * f["category"] + 0.6 * f["brand"])
    # Test a larger demand prior for common accessories.
    mass = 0.68 * fw + 0.32 * rc + 0.66 * rv + 2.3 * g + 0.12 * sd
    return (0.38 * z + 2.25 * mass.log1p() + 1.02 * p +
            1.65 * t + 0.9 * d + 0.75 * f["category"])
