import torch


def score(trial, domain, family, f):
    music = domain == "music"
    neural = f["neural"]
    pop = f["pop"]
    title = 0.4 * f["title"] + 0.4 * f["title_c"] + 0.2 * f["decay"]
    affinity = f["category"] + (0.25 if music else 0.75) * f["brand"]
    content = 2.5 * title + 1.2 * f["desc_c"] + 0.5 * affinity
    support = (0.45 * f["forward"].expm1() + 0.25 * f["recent"].expm1()
               + 0.16 * f["reverse"].expm1() + 0.14 * f["same_day"].expm1())
    pairs = 1.6 * support.log1p() + 0.55 * f["graph"]

    if trial == 4:
        # Increase the prior while preserving the relative mix of edges.
        if music:
            return 0.32 * neural + 1.65 * pop + pairs + content
        return (0.5 if family == "slm" else 0.2) * neural + 2.1 * pop + pairs + 0.6 * content

    if trial == 5:
        # Let several sources of co-review evidence reinforce one another.
        relation = (0.75 * f["forward"] + 0.54 * f["recent"]
                    + 0.46 * f["reverse"] + 0.26 * f["same_day"]
                    + 1.3 * f["graph"])
        if music:
            return 0.65 * neural + 1.05 * pop + relation + content
        return (0.58 if family == "slm" else 0.23) * neural + 1.24 * pop + relation + 0.4 * content

    if music:
        # Restore the stronger description and title terms from proposal 1.
        return ((1.05 if family == "gr" else 0.48) * neural + 0.83 * pop
                + 1.64 * support.log1p() + 0.36 * f["graph"]
                + 3.5 * title + 2.9 * f["desc_c"] + 1.05 * affinity)

    # Test a popularity-dominated ordering with small contextual adjustments.
    return ((0.72 if family == "slm" else 0.17) * neural + 3.7 * pop
            + 0.92 * f["forward"] + 0.46 * f["recent"]
            + 0.25 * f["graph"] + 0.4 * content)
