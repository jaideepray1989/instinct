import torch

def score(trial, domain, family, f):
    neural = f["neural"]
    if trial == 1:
        return (f["base"] - 0.3 * f["pop"] + 3.0 * f["desc_c"]
                + 0.9 * f["category"] + 0.8 * f["title_c"])
    z = (neural - neural.mean(1, keepdim=True)) / neural.std(1, keepdim=True).clamp_min(0.05)
    if trial == 2:
        # Combined directed and shared-reviewer evidence with a positive item prior.
        text = 2.0 * f["title_c"] + 2.5 * f["desc_c"] + 1.2 * f["decay"]
        edge = (0.95 * f["forward"] + 0.35 * f["recent"]
                + 0.4 * f["reverse"] + 1.1 * f["graph"])
        return (0.35 * z.clamp(-4, 4) + edge + text + 1.05 * f["pop"]
                + 0.75 * f["category"] + 0.65 * f["brand"])
    # Favor text and shared-reviewer links. Test if low counts signal holdout items.
    text = 2.0 * f["title"] + 3.5 * f["title_c"] + 4.0 * f["desc_c"]
    edge = 0.55 * f["forward"] + 0.15 * f["recent"] + 1.35 * f["graph"] + 0.2 * f["same_day"]
    return (0.16 * z.clamp(-4, 4) + edge + text - 0.65 * f["pop"]
            + 1.1 * f["category"] + 1.0 * f["brand"])
