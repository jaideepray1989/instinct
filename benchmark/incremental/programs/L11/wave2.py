import torch

def score(trial, domain, family, f):
    n = f['neural']
    z = (n-n.mean(1, keepdim=True))/n.std(1, keepdim=True).clamp_min(1e-5)
    z = z.clamp(-3., 4.)
    t = .46*f['title']+.38*f['title_c']+.16*f['decay']
    d = f['desc_c']
    b, c, p = f['brand'], f['category'], f['pop']
    sem = 3.6*t + 1.1*d + 1.25*b + .65*c
    fw, rec, rv = f['forward'], f['recent'], f['reverse']
    sd, g = f['same_day'], f['graph']
    directed = .65*fw.expm1() + .35*rec.expm1()
    peers = .36*rv.expm1()+.64*sd.expm1()
    graph = g.expm1()
    if domain == 'instruments':
        if trial == 4:
            pair = .7*(directed + .66*peers + graph).log1p()+.3*fw+.2*g
            return pair + .35*sem + 1.33*p + .11*z
        if trial == 5:
            # A softer transition from no evidence to singleton edges.
            pair = 1.5*(.14*directed + .18*peers + .48*graph).log1p()
            return pair + .36*sem + .82*p + .12*z
        pair = .52*fw+.18*rec+.13*rv+.23*sd+.47*g
        return pair + .65*t + .3*d + 1.05*b + .47*c + .78*p + .2*z
    if trial == 4:
        pair = .54*(directed + .45*peers + graph).log1p()+.38*fw+.14*rec+.19*g
        return pair + .83*sem + .52*p + (.39 if family=='gr' else .24)*z
    if trial == 5:
        pair = .62*(directed + peers + 2.5*graph).log1p()+.46*g+.12*fw
        return pair + 3.65*t + .7*d + .38*c + .55*b + .46*p + .11*z
    pair = 1.33*(.17*directed + .13*peers + .37*graph).log1p()+.2*fw
    return pair + .68*sem + .41*p + .25*z
