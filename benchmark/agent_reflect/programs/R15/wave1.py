import torch


def score(trial, domain, family, f):
    music = domain == "music"
    z = f["neural"]
    z = ((z - z.mean(1, keepdim=True)) / z.std(1, keepdim=True).clamp_min(1e-5)).clamp(-4., 4.)
    popularity = f["pop"]
    fw, rv, graph = f["forward"], f["reverse"], f["graph"]
    title = 0.45 * f["title"] + 0.25 * f["decay"] + 0.55 * f["title_c"]
    desc = f["desc_c"] + 0.25 * f["desc"]
    if music:
        affinity = 1.3 * title + 2.1 * desc + 1.2 * f["category"] + 0.9 * f["brand"]
    else:
        affinity = 1.8 * title + 0.8 * desc + 0.4 * f["category"] + 1.0 * f["brand"]
    if trial == 1:
        # Reviewer overlap with extra weight for temporally close pairs.
        pairs = 1.15 * graph + 0.43 * fw + 0.22 * rv + 0.16 * f["recent"] + 0.12 * f["same_day"]
        return pairs + 0.60 * popularity + 0.18 * z + affinity
    if trial == 2:
        # Emphasize high normalized overlap, including distant co-reviews.
        pairs = 2.2 * graph + 0.25 * fw + 0.12 * rv
        return pairs + 0.52 * popularity + 0.085 * z + 0.39 * affinity
    # Rely more on text, metadata, and the network, including for unseen pairs.
    pairs = 0.5 * graph + 0.48 * fw + 0.16 * rv + 0.13 * f["recent"]
    return pairs + 0.75 * popularity + 0.32 * z + 1.75 * affinity
