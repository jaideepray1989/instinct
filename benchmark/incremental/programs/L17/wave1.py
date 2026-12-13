import torch


def score(trial, domain, family, f):
    music = domain == "music"
    p = f["pop"]
    n = f["neural"]
    fw = f["forward"]
    rv = f["reverse"]
    g = f["graph"]
    title = 0.55 * f["title_c"] + 0.35 * f["title"] + 0.10 * f["decay"]
    text = (3.3 if music else 2.4) * title + (2.3 if music else 1.8) * f["desc_c"]
    attrs = (0.8 if music else 0.55) * f["category"] + (1.3 if music else 0.55) * f["brand"]
    if trial == 1:
        # A mix of directional evidence and shared reviewers with a count prior.
        edges = 0.42 * fw + 0.14 * rv + 0.35 * g + 0.07 * f["recent"]
        return 0.32 * n + 0.82 * p + text + attrs + (1.3 if music else 1.) * edges
    if trial == 2:
        # Give more weight to reviewer overlap, including unordered histories.
        edges = 0.78 * g + 0.25 * fw + 0.18 * rv + 0.05 * f["same_day"]
        return 0.27 * n + 0.52 * p + 0.7 * (text + attrs) + edges
    # Favor frequently reviewed items and content matches over sparse counts.
    edges = 0.17 * fw + 0.05 * rv + 0.13 * g
    return 0.20 * n + 1.10 * p + 1.12 * text + attrs + (2.0 if music else 1.0) * edges
