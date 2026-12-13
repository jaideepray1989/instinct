import torch

def score(trial, domain, family, f):
    n = f['neural']
    z = (n - n.mean(1, keepdim=True)) / n.std(1, keepdim=True).clamp_min(.001)
    z = z.clamp(-4., 4.)
    p, g, a, r, s = f['pop'], f['graph'], f['forward'], f['reverse'], f['same_day']
    recent, b, k = f['recent'], f['brand'], f['category']
    t, c, d = f['title'], f['title_c'], f['desc_c']
    music = domain == 'music'
    text = 2*t + 1.7*c + .8*d + b + .7*k
    links = .55*a + .28*recent + .35*r + .20*s
    if trial == 4:
        return 2.75*g + links + (.68 if music else 1.)*p + .16*z + text
    if trial == 5:
        if music:
            return (1.6*g + 1.25*links + .34*p + .12*z + 3.5*t +
                    2.4*c + 1.2*d + .5*f['decay'] + .6*b + .6*k)
        return (1.65*g + .48*a + .42*r + .5*s + .25*recent + 1.22*p +
                .12*z + 1.5*t + 1.35*c + .8*d + 2.25*b + .25*k)
    return (1.00*g + 1.21*a + .68*recent + .48*r + .17*s +
            (.62 if music else 1.18)*p + .18*z +
            (1.1 if music else .87)*text)
