import torch


def score(trial, domain, family, f):
    music = domain == "music"
    if trial == 1:
        return f["base"] + (1.9 if music else 1.55) * f["desc_c"]

    if trial == 2:
        # Average related edge signals. Preserve the directional advantage.
        edges = (0.72 * f["forward"] + 0.23 * f["recent"]
                 + 0.22 * f["reverse"] + 0.42 * f["graph"])
        text = 2.4 * f["title"] + 2.5 * f["title_c"] + 1.55 * f["desc_c"]
        attrs = (1.25 if music else 0.65) * f["category"]
        return 0.5 * f["neural"] + edges + text + attrs + 0.57 * f["pop"]

    # Test if the learned prior suffices when semantic affinity is strong.
    text = 3.6 * f["title_c"] + 2.8 * f["decay"] + 2.5 * f["desc_c"]
    return (0.65 * f["neural"] + 1.15 * f["forward"] + 0.30 * f["graph"]
            + text + 0.85 * f["category"] - 0.32 * f["pop"])
