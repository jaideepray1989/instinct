import torch


def score(trial, domain, family, f):
    music = domain == "music"
    desc = f["desc_c"]
    if trial == 1:
        return f["base"] + (3.5 if music else 2.5) * desc

    n = f["neural"]
    n = n - n.mean(dim=1, keepdim=True)
    n = n / n.square().mean(dim=1, keepdim=True).sqrt().clamp_min(0.1)
    n = 3.0 * torch.tanh(n / 3.0)
    fw, graph, pop = f["forward"], f["graph"], f["pop"]
    t, tc = f["title"], f["title_c"]
    if trial == 2:
        edges = 0.64 * fw + 0.20 * f["recent"] + 0.85 * graph + 0.14 * f["reverse"]
        text = (2.0 if music else 1.8) * t + 1.0 * tc + (2.5 if music else 1.5) * desc
        return edges + text + 0.72 * pop + 0.28 * n + 0.40 * f["category"]

    edges = 0.25 * fw + 0.55 * graph + 0.08 * f["recent"]
    text = 1.6 * t + (2.6 if music else 1.7) * desc + 0.55 * tc
    return 1.15 * pop + edges + text + 0.12 * n + 0.25 * f["category"]
