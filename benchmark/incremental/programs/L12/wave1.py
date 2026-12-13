import torch


def score(trial, domain, family, f):
    music = domain == "music"
    if trial == 1:
        # Test whether the most consistent auxiliary improvement transfers.
        return f["base"] + 3.0 * f["desc_c"]

    # Stabilize the scale across architectures and refits.
    z = f["neural"]
    z = (z - z.mean(1, keepdim=True)) / z.std(1, keepdim=True).clamp_min(0.05)
    z = 4.0 * torch.tanh(z / 4.0)
    direct = 0.7 * f["forward"].expm1() + 0.3 * f["recent"].expm1()
    if trial == 2:
        # Pool related counts before compression so redundant pairs saturate.
        affinity = direct + 0.6 * f["reverse"].expm1() + 1.8 * f["graph"].expm1()
        return (0.55 * z + 2.4 * affinity.log1p() + 0.18 * f["forward"] +
                0.47 * f["pop"] + 2.6 * f["title"] + 1.9 * f["desc_c"] +
                (0.25 if music else 0.7) * f["category"])
    # Test metadata-led matching when co-reviews are scarce.
    affinity = direct + 0.32 * f["reverse"].expm1() + 0.55 * f["graph"].expm1()
    return (0.52 * z + 1.35 * affinity.log1p() + 0.34 * f["pop"] +
            3.1 * f["title_c"] + 2.3 * f["decay"] + 4.0 * f["desc_c"] +
            (1.0 if music else 1.45) * f["category"] + 0.8 * f["brand"])
