import torch


def score(trial, domain, family, f):
    music = domain == "music"
    if trial == 4:
        # Hold all other terms at trial 2 values for a direct contrast.
        edges = (0.72 * f["forward"] + 0.23 * f["recent"]
                 + 0.22 * f["reverse"] + 0.42 * f["graph"])
        desc_weight = 4.5 if music else (2.75 if family == "gr" else 0.0)
        text = 2.4 * f["title"] + 2.5 * f["title_c"] + desc_weight * f["desc_c"]
        attrs = (1.25 if music else 0.65) * f["category"]
        return 0.5 * f["neural"] + edges + text + attrs + 0.57 * f["pop"]

    if trial == 5:
        # Shift weight from the learned component to shared reviewers.
        edges = (0.64 * f["forward"] + 0.23 * f["recent"]
                 + 0.25 * f["reverse"] + 1.12 * f["graph"])
        if music:
            return (0.13 * f["neural"] + edges + 1.8 * f["title_c"]
                    + 1.45 * f["title"] + 4.25 * f["desc_c"]
                    + 1.25 * f["category"] + 0.48 * f["pop"])
        return ((0.52 if family == "slm" else 0.2) * f["neural"]
                + edges + 1.8 * f["title"] + 2.0 * f["title_c"]
                + 0.75 * f["desc_c"] + 0.7 * f["category"] + 1.06 * f["pop"])

    if music:
        # Keep directional transitions prominent and prioritize album descriptions.
        return ((0.72 if family == "gr" else 0.2) * f["neural"]
                + 1.22 * f["forward"] + 0.38 * f["recent"] + 0.4 * f["graph"]
                + 2.2 * f["title"] + 0.9 * f["title_c"] + 6.1 * f["desc_c"]
                + 0.85 * f["category"] + 0.29 * f["pop"])

    # Test a stronger count prior under a softer edge mixture.
    return ((0.6 if family == "slm" else 0.18) * f["neural"]
            + 0.6 * f["forward"] + 0.2 * f["recent"] + 0.42 * f["graph"]
            + 0.15 * f["reverse"] + 2.6 * f["title_c"] + 2.3 * f["decay"]
            + 0.6 * f["category"] + 0.45 * f["brand"] + 1.32 * f["pop"])
