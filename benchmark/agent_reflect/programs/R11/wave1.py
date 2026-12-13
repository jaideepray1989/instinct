import torch


def score(trial, domain, family, f):
    music = domain == "music"
    if trial == 1:
        return f["base"] + (2.8 if music else 2.25) * f["desc_c"]

    # Keep the neural scale comparable across the three prediction heads.
    z = f["neural"]
    z = (z - z.mean(1, keepdim=True)) / z.std(1, keepdim=True).clamp_min(.05)
    z = z.clamp(-3.5, 3.5)
    title = .65 * f["title_c"] + .35 * f["title"]
    if trial == 2:
        # Mix directed transitions with evidence from all co-reviewers.
        edges = (.72 * f["forward"] + .24 * f["recent"] +
                 .48 * f["reverse"] + 1.20 * f["graph"])
        return (.44 * z + edges + .82 * f["pop"] +
                (4.3 if music else 3.3) * title + 1.7 * f["desc_c"])

    # More emphasis on semantic matches, less on individual pair counts.
    text = ((6.7 if music else 5.6) * title + 3.5 * f["desc_c"]
            + (.95 if music else .42) * f["category"])
    edges = (.64 * f["forward"] + .22 * f["reverse"] +
             .68 * f["graph"])
    return .28 * z + text + edges + .46 * f["pop"]
