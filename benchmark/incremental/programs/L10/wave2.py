import torch


def score(trial, domain, family, f):
    n = f['neural']
    z = ((n - n.mean(dim=1, keepdim=True)) / n.std(dim=1, keepdim=True).clamp_min(1e-5)).clamp(-3, 3)
    F, R, T, S, G = f['forward'], f['reverse'], f['recent'], f['same_day'], f['graph']
    pop = f['pop']
    title = 0.52 * f['title_c'] + 0.27 * f['title'] + 0.21 * f['decay']
    desc = f['desc_c']
    cat, brand = f['category'], f['brand']
    # Pool the evidence in count space before taking logarithms.
    direct = 0.8 * F.expm1() + 0.5 * T.expm1()
    other = 0.75 * R.expm1() + 0.65 * S.expm1()
    graph = G.expm1()
    if domain == 'music':
        content = 2.2 * title + 3.6 * desc + 0.5 * cat + 1.15 * brand
        if trial == 4:
            # Give more weight to reviewers who rate few items.
            vote = (0.5 * direct + 0.5 * other + 5 * graph).log1p()
            return vote + 0.85 * G + 0.2 * content + 0.23 * pop + 0.09 * z
        if trial == 5:
            # Test a stronger preference for links to less common albums.
            vote = (direct + other + 2 * graph).log1p()
            return 1.35 * vote + 0.28 * G - 0.16 * pop + 0.15 * content + 0.055 * z
        # Prefer temporally directed matches and smooth low-count links.
        vote = (0.58 * direct + 0.26 * other + 0.8 * graph).log1p()
        return 1.42 * vote + 0.43 * G + 0.2 * F + 0.52 * pop + 0.37 * content + 0.09 * z
    learned = (0.36 if family == 'slm' else 0.15) * z
    content = 3.1 * title + 1.6 * desc + 0.85 * (cat + brand)
    if trial == 4:
        link = 0.48 * F + 0.29 * T + 0.33 * R + 0.33 * S + 0.9 * G
        return link + content + 0.9 * pop + learned
    if trial == 5:
        link = (0.38 * direct + 0.35 * other + 1.3 * graph).log1p()
        return 1.15 * link + 0.77 * G + 0.18 * F + 0.69 * content + 0.94 * pop + learned
    link = 0.67 * F + 0.58 * T + 0.18 * R + 0.15 * S + 0.84 * G
    return link + 2.15 * title + 1.2 * f['decay'] + 0.78 * desc + 0.58 * cat + 1.2 * brand + 0.73 * pop + learned
