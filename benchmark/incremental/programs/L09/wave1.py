import torch


def score(trial, domain, family, f):
    if trial == 1:
        return f['base'] + 3.0*f['desc_c']
    inst = domain == 'instruments'
    title = (2.0*f['title'] + 1.0*f['decay'] + 1.5*f['title_c'])
    desc = 2.5*f['desc_c']
    attr = (0.9 if inst else 0.5)*f['category'] + (0.6 if inst else 1.0)*f['brand']
    if trial == 2:
        edges = (1.25*f['forward'] + 0.25*f['recent'] + 0.25*f['reverse']
                 + 0.9*f['graph'] + 0.08*f['same_day'])
        return 0.75*f['neural'] + edges + title + desc + attr + 0.5*f['pop']
    # Pool related edge counts before compressing, so a single pair counted
    # by several graph views does not earn several large additive terms.
    edges = torch.log1p(0.45*f['forward'].expm1() + 0.2*f['recent'].expm1()
                        + 0.3*f['reverse'].expm1() + 6.0*f['graph'].expm1()
                        + 0.08*f['same_day'].expm1())
    return 0.25*f['neural'] + 1.75*edges + 0.55*(title + desc + attr) + 0.9*f['pop']
