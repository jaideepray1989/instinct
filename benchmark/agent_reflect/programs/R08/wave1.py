import torch

def score(trial, domain, family, f):
    n = f['neural']
    z = (n - n.mean(1, keepdim=True)) / n.std(1, keepdim=True).clamp_min(.001)
    z = z.clamp(-4., 4.)
    p = f['pop']
    t = f['title']
    c = f['title_c']
    d = f['desc_c']
    g = f['graph']
    links = .55*f['forward'] + .28*f['recent'] + .35*f['reverse'] + .20*f['same_day']
    b = f['brand']
    k = f['category']
    if trial == 1:
        return (1.35*g + links + 1.0*p + .21*z + 2*t + 1.7*c +
                .8*d + 1.0*b + .7*k)
    if trial == 2:
        return (.54*g + .54*links + 1.15*p + .22*z + 2.3*t + 4.3*c +
                1.45*f['decay'] + 2.1*d + 1.7*b + 1.4*k)
    return (.53*g + .49*links + 1.85*p + .31*z + 1.6*t +
            1.1*c + .6*d + .7*b + .55*k)
