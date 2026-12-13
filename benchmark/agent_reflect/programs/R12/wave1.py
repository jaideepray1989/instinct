import torch


def score(trial, domain, family, f):
    music = domain == 'music'
    d = f['desc_c']
    if trial == 1:
        # Isolate description agreement on the original score scale.
        return f['base'] + (3.0 if music else 2.4) * d

    n = f['neural']
    t = f['title']
    p = f['pop']
    a = f['forward']
    if trial == 2:
        # Treat rare pairs as weak evidence until the catalog text agrees.
        text = 3.3 * t + (4.5 if music else 2.6) * f['title_c'] + 2.6 * d
        return (0.45 * n + 1.05 * a + text + (0.42 if music else 0.82) * p
                + 0.65 * f['category'] + (0.3 if music else 0.9) * f['brand'])

    # Separate ordered co-occurrences from weaker symmetric support.
    rel = (0.92 * a + 0.38 * f['recent'] + 0.58 * f['reverse']
           + 0.68 * f['graph'] + 0.18 * f['same_day'])
    text = 3.6 * t + 1.15 * f['title_c'] + 1.7 * d
    return rel + text + 0.50 * n + (0.37 if music else 0.58) * p
