import torch


def score(trial, domain, family, f):
    music = domain == 'music'
    forward = f['forward'].expm1()
    recent = f['recent'].expm1()
    reverse = f['reverse'].expm1()
    graph = f['graph'].expm1()
    same_day = f['same_day'].expm1()
    learned = (0.07 if family == 'gr' and music else 0.025) * f['neural']
    text = 0.65 * f['title_c'] + 0.35 * f['title']
    if trial == 4:
        # Emphasize the reviewer graph while retaining the direction of interactions.
        pairs = 0.23*forward + 0.10*recent + 0.19*reverse + 2.5*graph + 0.06*same_day
        return (learned + torch.log1p(pairs) + 0.38*f['pop']
                + 0.42*text + 0.43*f['desc_c'])
    if trial == 5:
        # Increase the prior for frequent items, especially on the smaller catalog.
        pairs = 0.45*forward + 0.22*recent + 0.30*reverse + 1.15*graph + 0.09*same_day
        return (learned + torch.log1p(0.55*pairs) + (0.65 if music else 0.84)*f['pop']
                + 0.62*text + 0.65*f['desc_c'])
    # Blend graph and directional estimates after separate log smoothing.
    pairs = 0.52*forward + 0.22*recent + 0.26*reverse + 0.08*same_day
    links = 0.54*torch.log1p(0.65*pairs) + 0.46*torch.log1p(1.8*graph)
    return (learned + links + 0.47*f['pop'] + (1.25 if music else 0.92)*text
            + (1.25 if music else 0.90)*f['desc_c'] + 0.25*f['category'])
