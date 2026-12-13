import torch


def score(trial, domain, family, f):
    music = domain == 'music'
    if trial == 1:
        return f["base"] + (3.0 if music else 2.0) * f["desc_c"]

    n = f["neural"]
    p = f["pop"]
    fw = f["forward"]
    rv = f["reverse"]
    g = f["graph"]
    if trial == 2:
        # Blend sequential and symmetric neighborhood evidence.
        text = (2.0 if music else 3.0) * f['title'] + 1.5 * f['title_c']
        text = text + (2.5 if music else 1.8) * f['desc_c']
        prior = 0.65 * p + 0.38 * n
        return prior + 0.75 * fw + 0.35 * rv + 1.05 * g + text + 0.6 * f["category"]

    # Use the whole reviewer neighborhood as the main signal. Restore
    # some popularity lost to normalization and retain a small learned term.
    z = (n - n.mean(1,keepdim=True)) / n.std(1,keepdim=True).clamp_min(0.5)
    prior = 0.9 * p + 0.22 * z.clamp(-4, 4)
    edges = 2.25 * g + 0.32 * fw + 0.16 * rv
    text = (1.5 if music else 2.8) * f['title_c'] + (1.9 if music else 1.25) * f['desc_c']
    return prior + edges + text + 0.55 * f["category"] + (0.0 if music else 0.5) * f["brand"]
