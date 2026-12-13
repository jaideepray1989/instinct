import torch


def score(trial, domain, family, f):
    music = domain == "music"
    affinity = f["category"] + (0.25 if music else 0.75) * f["brand"]
    if trial == 1:
        return f["base"] + 3.0 * f["desc_c"] + 1.25 * affinity

    neural, pop = f["neural"], f["pop"]
    # Blend the raw and background-subtracted title representations.
    title = 0.4 * f["title"] + 0.4 * f["title_c"] + 0.2 * f["decay"]
    if trial == 2:
        # Emphasize product content, preserving some order and popularity.
        return (0.45 * neural + 0.65 * pop + 6.0 * title
                + (4.0 if music else 2.5) * f["desc_c"] + 1.35 * affinity
                + 0.58 * f["forward"] + 0.3 * f["recent"]
                + 0.35 * f["graph"] + 0.22 * f["reverse"])

    # Add evidence from multiple directions at the edge level before logging.
    support = (0.45 * f["forward"].expm1() + 0.25 * f["recent"].expm1()
               + 0.16 * f["reverse"].expm1() + 0.14 * f["same_day"].expm1())
    return (0.55 * neural + 1.0 * pop + 2.5 * title + 1.2 * f["desc_c"]
            + 0.5 * affinity + 1.6 * support.log1p() + 0.55 * f["graph"])
