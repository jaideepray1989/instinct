import torch


def score(trial, domain, family, f):
    inst = domain == 'instruments'
    prior = f['pop']
    learned = f['neural']
    attrs = (0.9 if inst else 0.5)*f['category'] + (0.6 if inst else 1.0)*f['brand']
    text = (2.0*f['title'] + f['decay'] + 1.5*f['title_c'] + 2.5*f['desc_c'])
    fw, rec, rev = f['forward'], f['recent'], f['reverse']
    graph, tie = f['graph'], f['same_day']
    if inst:
        # Probe smaller learned weights and a larger share of reviewer edges.
        if trial == 4:
            pool = (0.45*fw.expm1() + 0.2*rec.expm1() + 0.3*rev.expm1()
                    + 8*graph.expm1() + 0.08*tie.expm1())
            return 0.07*learned + 1.75*torch.log1p(pool) + 0.55*(text + attrs) + 0.85*prior
        if trial == 5:
            pool = (0.24*fw.expm1() + 0.12*rec.expm1() + 0.19*rev.expm1()
                    + 12*graph.expm1() + 0.05*tie.expm1())
            return 0.1*learned + 1.35*torch.log1p(pool) + 0.32*(text + attrs) + prior
        links = 0.56*fw + 0.18*rec + 0.38*rev + 1.85*graph + 0.12*tie
        return 0.2*learned + links + 0.61*text + 0.82*attrs + 0.74*prior

    if trial == 4:
        links = 1.25*fw + 0.25*rec + 0.25*rev + 0.9*graph + 0.08*tie
        return learned + links + 1.35*text + attrs + 0.24*prior
    if trial == 5:
        links = 0.92*fw + 0.21*rec + 0.52*rev + 1.95*graph + 0.17*tie
        return 0.52*learned + links + text + attrs + 0.4*prior
    pool = (0.45*fw.expm1() + 0.2*rec.expm1() + 0.3*rev.expm1()
            + 8.0*graph.expm1() + 0.08*tie.expm1())
    links = 1.25*torch.log1p(pool) + 0.45*fw + 0.7*graph
    return 0.76*learned + links + 1.12*text + attrs + 0.32*prior
