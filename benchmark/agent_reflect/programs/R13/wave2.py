import torch


def score(trial, domain, family, f):
    n, p = f['neural'], f['pop']
    x, y, z = f['forward'], f['reverse'], f['recent']
    g, d = f['graph'], f['same_day']
    t, c, e = f['title'], f['title_c'], f['desc_c']
    k, b = f['category'], f['brand']
    pair = .42*x + .26*y + .10*z + 1.2*g + .09*d
    if domain == 'music':
        learned = {'gr': .65, 'slm': .23, 'dnn': .38}[family] * n
        if trial == 4:
            return (.48*n + .72*p + pair + .75*t + .70*c + 1.1*e
                    + .5*k + .8*b)
        if trial == 5:
            # Keep some text evidence when no link is present.
            return (learned + .92*p + .25*x + .25*y + .12*z + 1.5*g
                    + 1.65*t + .6*c + .7*e + .25*k)
        return (learned + .35*p + .46*x + .32*y + .11*z + 1.9*g
                + .08*d + 1.8*t + 1.0*c + 1.45*e + .6*k + b)
    learned = {'gr': .09, 'slm': .40, 'dnn': .22}[family] * n
    if trial == 4:
        return (.48*n + .72*p + pair + .40*t + .4*c
                + .30*e + .20*k + .35*b)
    if trial == 5:
        return (learned + 1.12*p + .76*pair + .6*t + .4*c
                + .28*e + .2*k + .55*b)
    # Emphasize edges that come from more selective reviewers.
    return (learned + .84*p + .25*x + .17*y + .1*z + 1.85*g
            + .90*t + .65*c + .65*e + .45*k + .85*b)
