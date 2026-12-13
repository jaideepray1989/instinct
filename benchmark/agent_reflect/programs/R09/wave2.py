import torch


def score(trial, domain, family, f):
    music = domain == 'music'
    n = f['neural']
    p = f['pop']
    fw = f['forward']
    rv = f['reverse']
    g = f['graph']
    t = f['title']
    tc = f['title_c']
    d = f['desc_c']
    c = f['category']
    z = ((n - n.mean(1,keepdim=True)) / n.std(1,keepdim=True).clamp_min(0.5)).clamp(-4,4)
    if trial == 4:
        if music:
            text = 2.0 * t + 1.5 * tc + 5.0 * d
            prior = 0.65 * p + 0.38 * n
            return prior + 0.75 * fw + 0.35 * rv + 1.05 * g + text + 0.6 * c
        prior = 0.9 * p + 0.22 * z
        edges = 1.05 * g + 0.32 * fw + 0.16 * rv
        text = 2.8 * tc + 1.25 * d
        return prior + edges + text + 0.55 * c + 0.5 * f['brand']

    if trial == 5:
        # Pool counts before the log to treat missing directions more gently.
        counts = 0.48 * fw.expm1() + 0.27 * rv.expm1() + 0.25 * f['recent'].expm1()
        if music:
            prior = 0.43 * p + (0.48 if family == 'gr' else 0.14) * n
            text = 1.0 * t + 0.85 * tc + 2.9 * d + 0.95 * c
            return prior + text + 1.15 * counts.log1p() + 1.6 * g
        prior = 1.16 * p + 0.13 * z
        text = 1.7 * t + 1.7 * tc + 0.8 * d + 1.2 * c + 0.8 * f['brand']
        return prior + text + 0.66 * counts.log1p() + 1.4 * g

    if music:
        # Prioritize symmetric evidence and short-window links over raw titles.
        edges = 2.6 * g + 0.38 * fw + 0.24 * rv + 0.45 * f['recent']
        prior = 0.66 * p + (0.44 if family == 'gr' else 0.12) * z
        return prior + edges + 0.9 * tc + 3.0 * d + 1.2 * c
    prior = 0.54 * p + (0.74 if family == 'slm' else 0.14) * n
    text = 2.7 * t + 1.2 * f['decay'] + 1.4 * tc + 0.65 * d
    return prior + 0.95 * fw + 0.2 * rv + 1.6 * g + text + 0.3 * c
