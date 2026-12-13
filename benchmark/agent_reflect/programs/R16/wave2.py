import torch


def score(trial, domain, family, f):
    music = domain == "music"
    n = f["neural"]
    n = n - n.mean(dim=1, keepdim=True)
    n = n / n.square().mean(dim=1, keepdim=True).sqrt().clamp_min(0.1)
    n = 3.0 * torch.tanh(n / 3.0)
    fw, graph, pop = f["forward"], f["graph"], f["pop"]
    recent, rev = f["recent"], f["reverse"]
    t, tc = f["title"], f["title_c"]
    desc, cat = f["desc_c"], f["category"]
    if trial == 4:
        edges = 0.64 * fw + 0.20 * recent + 0.85 * graph + 0.14 * rev
        text = (2.0 if music else 1.8) * t + 1.0 * tc + (4.5 if music else 1.5) * desc
        return edges + text + 0.72 * pop + 0.28 * n + (0.40 if music else 1.5) * cat

    if music:
        if trial == 5:
            edges = 0.40 * fw + 0.20 * recent + 1.60 * graph + 0.27 * rev
            text = 1.5 * t + 0.65 * tc + 2.95 * desc + 0.5 * cat
            return edges + text + 0.42 * pop + 0.08 * n
        edges = 1.03 * fw + 0.25 * recent + 0.68 * graph + 0.08 * rev
        text = 2.75 * t + 0.6 * tc + 3.1 * desc + 0.4 * cat
        return edges + text + 0.32 * pop + (0.18 if family == "gr" else 0.1) * n

    if trial == 5:
        edges = 0.25 * fw + 0.15 * recent + 1.12 * graph + 0.10 * rev
        text = 1.6 * t + 0.70 * tc + 1.7 * desc + 0.4 * cat
        return edges + text + 0.94 * pop + 0.10 * n
    edges = 0.72 * fw + 0.14 * recent + 0.35 * graph
    text = 2.6 * t + 0.45 * tc + 1.0 * desc + 0.60 * cat
    return edges + text + 0.95 * pop + (0.23 if family == "dnn" else 0.09) * n
