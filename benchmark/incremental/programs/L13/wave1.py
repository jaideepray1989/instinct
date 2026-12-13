import torch


def score(trial, domain, family, f):
    if trial == 1:
        return f['base'] + 3.0 * f['desc_c']
    music = domain == 'music'
    # Pool partially overlapping evidence before applying log compression.
    forward = f['forward'].expm1()
    recent = f['recent'].expm1()
    reverse = f['reverse'].expm1()
    graph = f['graph'].expm1()
    same_day = f['same_day'].expm1()
    text = 0.6 * f['title_c'] + 0.4 * f['title']
    if trial == 2:
        pairs = 0.50 * forward + 0.26 * recent + 0.16 * reverse + 0.24 * graph + 0.08 * same_day
        return (0.30 * f['neural'] + 1.45 * torch.log1p(0.28 * pairs)
                + (3.6 if music else 2.8) * text + 2.25 * f['desc_c']
                + 0.75 * f['pop'] + 0.60 * f['category'] + 0.32 * f['brand'])
    pairs = 0.40 * forward + 0.20 * recent + 0.30 * reverse + 0.9 * graph + 0.18 * same_day
    return (0.08 * f['neural'] + 1.65 * torch.log1p(0.75 * pairs)
            + 1.25 * text + 1.00 * f['desc_c'] + 0.80 * f['pop'])
