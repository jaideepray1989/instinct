import torch


def score(trial, domain, family, f):
    music = domain == 'music'
    n = f['neural']
    n = ((n - n.mean(1, keepdim=True)) / n.std(1, keepdim=True).clamp_min(.05)).clamp(-3, 3)
    pop = f['pop']
    sequence = .64*f['forward'] + .36*f['recent']
    edges = .42*sequence + .21*f['reverse'] + .12*f['same_day'] + .9*f['graph']
    text = .48*f['title_c'] + .24*f['title'] + .18*f['decay'] + .10*f['desc_c']
    meta = (.42 if music else .95)*f['category'] + (1.25 if music else .95)*f['brand']

    if trial == 1:
        return .21*n + .84*pop + edges + (3.6 if music else 2.8)*text + meta
    if trial == 2:
        return .14*n + .32*pop + .58*edges + (6.0 if music else 4.7)*text + 1.6*meta + .55*f['desc_c']
    return .15*n + 1.08*pop + 1.35*edges + .42*sequence + 1.35*text + .45*meta
