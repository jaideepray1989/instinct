import torch


def score(trial, domain, family, f):
    music = domain == 'music'
    if trial == 1:
        # Descriptions may distinguish title matches that are generic.
        return f['base'] + (2.8 if music else 2.2)*f['desc_c']
    if trial == 2:
        # Degree-weighted neighbors. Pool evidence on count scale, then
        # apply a single log so repeated evidence has diminishing returns.
        pair = (0.70*torch.expm1(f['forward']) + 0.3*torch.expm1(f['recent'])
                + 0.42*torch.expm1(f['reverse']) + 0.28*torch.expm1(f['same_day'])
                + 7.5*torch.expm1(f['graph']))
        return (1.85*torch.log1p(pair) + 0.48*f['neural'] + 0.75*f['pop']
                + 3.3*f['title'] + 1.7*f['title_c'] + 1.6*f['desc_c'])
    # A conservative pair prior, with higher weight on current interest.
    pop = 1.12 if music else 1.3
    return (0.32*f['neural'] + pop*f['pop'] + 0.85*f['forward']
            + 0.24*f['recent'] + 2.0*f['title'] + 2.5*f['decay']
            + 2.5*f['title_c'] + 2.6*f['desc_c'] + 0.8*f['category']
            + (0.4 if music else 0.85)*f['brand'])
