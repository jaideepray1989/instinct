import torch


def score(trial, domain, family, f):
    music = domain == 'music'
    n = f['neural']
    z = ((n - n.mean(dim=1, keepdim=True)) / n.std(dim=1, keepdim=True).clamp_min(1e-5)).clamp(-3, 3)
    F, R, T, S, G = f['forward'], f['reverse'], f['recent'], f['same_day'], f['graph']
    pop = f['pop']
    title = 0.52 * f['title_c'] + 0.27 * f['title'] + 0.21 * f['decay']
    desc = f['desc_c']
    text = (2.2 if music else 3.1) * title + (3.6 if music else 1.6) * desc
    labels = (0.5 if music else 0.85) * f['category'] + (1.15 if music else 0.85) * f['brand']
    if trial == 1:
        link = 0.62 * F + 0.32 * T + 0.40 * R + 0.35 * S + 0.85 * G
        return link + text + labels + (0.43 if music else 0.68) * pop + 0.26 * z
    counts = 0.8 * F.expm1() + 0.5 * T.expm1() + 0.75 * R.expm1() + 0.65 * S.expm1() + 2 * G.expm1()
    if trial == 2:
        return 1.72 * counts.log1p() + 0.6 * G + 0.42 * (text + labels) + 0.32 * pop + 0.14 * z
    link = (0.23 * counts).log1p()
    return link + 0.25 * F + 1.33 * text + 1.42 * labels + (0.77 if music else 1.00) * pop + 0.27 * z
