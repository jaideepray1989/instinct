import torch


def score(trial, domain, family, f):
    music = domain == 'music'
    n, p, a = f['neural'], f['pop'], f['forward']
    b, r, g, s = f['recent'], f['reverse'], f['graph'], f['same_day']
    t, c, d = f['title'], f['title_c'], f['desc_c']
    if trial == 4:
        # Only change the graph coefficient relative to trial 3.
        rel = 0.92*a + 0.38*b + 0.58*r + (2.2 if music else 1.95)*g + 0.18*s
        return rel + (3.6*t + 1.15*c + 1.7*d) + 0.50*n + (0.37 if music else 0.58)*p

    if trial == 5:
        # Preserve pair direction but give the reverse edges nearly equal weight.
        rel = 0.93*a + 0.23*b + 0.98*r + 1.28*g + 0.30*s
        if music:
            return rel + 2.15*t + 0.8*c + 3.4*d + 0.20*p + (0.4 if family == 'gr' else 0.13)*n
        return (rel + 2.5*t + 1.4*c + 1.45*d + 0.86*p
                + (0.55 if family == 'slm' else 0.12)*n + 0.65*f['brand'])

    # Pool on the edge scale before taking logs. Reduce the penalty for
    # frequently reviewed destinations and smooth the weakest edges.
    strength = (0.72*torch.expm1(a) + 0.22*torch.expm1(b)
                + 0.62*torch.expm1(r) + 0.17*torch.expm1(s)
                + 2.8*torch.expm1(g))
    affinity = torch.log1p(strength * torch.exp(0.38*(p-3.0)) / 3.5)
    if music:
        return (2.5*affinity + 0.6*g + 3.0*d + 2.65*t + 0.9*c
                + 0.14*p + (0.5 if family == 'gr' else 0.16)*n)
    return (1.95*affinity + 0.45*g + 1.5*d + 3.65*t + 1.8*c
            + 0.52*p + (0.6 if family == 'slm' else 0.19)*n
            + 0.7*f['brand'] + 0.5*f['category'])
