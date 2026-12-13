import torch


def score(trial, domain, family, f):
    music = domain == "music"
    net = f["neural"]
    fw, rev, rec = f["forward"], f["reverse"], f["recent"]
    graph, same = f["graph"], f["same_day"]
    pop = f["pop"]
    title = 0.5 * f["title"] + 0.5 * f["title_c"]
    decay, desc = f["decay"], f["desc_c"]
    brand, cat = f["brand"], f["category"]
    if trial == 4:
        if music:
            union = torch.log1p(fw.expm1() + rev.expm1() + 0.65 * same.expm1())
            pair = 0.31 * fw + 0.21 * rec + 0.18 * rev + 1.74 * graph + 0.12 * same + 0.25 * union
            text = 2.32 * title + 1.14 * desc + 0.82 * decay
            learned = 0.45 if family == "gr" else 0.21
            return learned * net + pair + text + 1.0 * brand + 0.4 * cat + 0.75 * pop
        pair = 0.59 * fw + 0.28 * rec + 0.34 * rev + 1.08 * graph + 0.22 * same
        text = 2.85 * title + 1.56 * desc + 1.23 * decay
        learned = 0.62 if family == "slm" else 0.37
        return learned * net + pair + text + 0.95 * brand + 0.83 * cat + 0.63 * pop
    if trial == 5:
        # Count agreement in either direction once. Favor low-degree reviewers.
        edges = fw.expm1() + 0.86 * rev.expm1() + 0.45 * same.expm1()
        neighbor = torch.log1p(1.9 * graph.expm1())
        pair = 0.31 * torch.log1p(edges) + 0.15 * rec + 2.02 * neighbor
        text = 2.6 * title + 1.6 * desc + 1.21 * decay
        meta = (1.0 if music else 0.9) * brand + (0.36 if music else 0.8) * cat
        return 0.13 * net + pair + text + meta + 0.8 * pop
    # Increase the weight of unusually strong shared-reviewer edges. Moderate
    # the global popularity prior where there is direct neighborhood support.
    pair = 0.46 * fw + 0.25 * rec + 0.26 * rev + 0.16 * same
    pair = pair + 3.1 * torch.log1p(0.55 * graph.expm1())
    support = 1.0 - torch.exp(-graph)
    prior = (0.92 - 0.36 * support) * (pop - (2.85 if music else 2.6))
    text = (2.65 - 0.64 * support) * title + 1.22 * desc + 1.12 * decay
    meta = 0.85 * brand + (0.33 if music else 0.65) * cat
    return 0.32 * net + pair + text + meta + prior
