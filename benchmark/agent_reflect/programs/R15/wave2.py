import torch


def score(trial, domain, family, f):
    music = domain == 'music'
    z = f["neural"]
    z = ((z - z.mean(1, keepdim=True)) / z.std(1, keepdim=True).clamp_min(1e-5)).clamp(-4., 4.)
    p = f["pop"]
    fw, rv, g = f["forward"], f["reverse"], f["graph"]
    rc, sd = f["recent"], f["same_day"]
    title = 0.45 * f["title"] + 0.25 * f["decay"] + 0.55 * f["title_c"]
    desc = f["desc_c"] + 0.25 * f["desc"]
    if music:
        affinity = 1.3 * title + 2.1 * desc + 1.2 * f["category"] + 0.9 * f["brand"]
    else:
        affinity = 1.8 * title + 0.8 * desc + 0.4 * f["category"] + 1.0 * f["brand"]
    if trial == 4:
        # Keep the balanced blend and shift some neural weight to the explicit prior.
        pairs = 1.15 * g + 0.43 * fw + 0.22 * rv + 0.16 * rc + 0.12 * sd
        if music:
            return pairs + 0.55 * p + 0.04 * z + 0.84 * affinity
        return pairs + 0.83 * p + 0.05 * z + 1.05 * affinity
    if trial == 5:
        # Pool co-review evidence before compressing it. The different windows
        # often capture the same underlying event.
        pooled = torch.log1p(0.8 * g.expm1() + 0.22 * fw.expm1() + 0.10 * rv.expm1()
                             + 0.12 * rc.expm1() + 0.06 * sd.expm1())
        pairs = 1.48 * pooled + 0.27 * fw + 0.14 * rv
        if music:
            semantic = 0.65 * title + 2.7 * desc + 0.85 * f["category"] + 0.75 * f["brand"]
            return pairs + 0.59 * p + 0.08 * z + semantic
        return pairs + 0.76 * p + 0.10 * z + 0.78 * affinity
    # Test directed and recent evidence more strongly than broad overlap.
    pairs = 0.80 * g + 0.69 * fw + 0.23 * rv + 0.32 * rc + 0.10 * sd
    if music:
        return pairs + 0.48 * p + 0.075 * z + 0.9 * affinity
    semantic = 1.25 * title + 0.55 * desc + 0.65 * f["decay"] + 1.45 * f["brand"] + 0.18 * f["category"]
    return pairs + 0.70 * p + 0.13 * z + semantic
