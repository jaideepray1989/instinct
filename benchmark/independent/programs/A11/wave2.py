import torch


def score(trial, domain, family, f):
    music = domain == "music"
    neural = f["neural"]
    z = (neural - neural.mean(1, keepdim=True)) / (
        neural.std(1, keepdim=True, unbiased=False) + 1e-5
    )
    net = {"gr": 0.16, "slm": 0.21, "dnn": 0.20}[family] * 2.5 * torch.tanh(0.4 * z)
    fw, rev = f["forward"], f["reverse"]
    near, same, graph = f["recent"], f["same_day"], f["graph"]
    pop = f["pop"]
    title = 0.44 * f["title_c"] + 0.32 * f["title"] + 0.24 * f["decay"]
    desc = f["desc_c"]
    attrs = ((0.55 if music else 0.65) * f["category"]
             + (1.3 if music else 0.65) * f["brand"])

    if trial == 4:
        # Favor the observed order of reviews, keeping graph and content support.
        edges = (1.14 * graph + 0.94 * fw + 0.30 * near
                 + 0.11 * rev + 0.18 * same)
        return (edges + (0.86 if music else 1.19) * pop
                + (2.20 if music else 1.88) * title + 0.73 * desc
                + attrs + net)

    if trial == 5:
        # Prioritize directional links, especially transitions in the shorter window.
        edges = (0.66 * graph + 1.38 * fw + 0.52 * near
                 + 0.05 * rev + 0.08 * same)
        return (edges + (0.58 if music else 1.01) * pop
                + (1.52 if music else 1.35) * title + 0.34 * desc
                + 0.64 * attrs + 0.75 * net)

    # Raise the support needed for a large edge bonus. Keep independent
    # logarithms so agreement between different views still matters.
    edges = (1.65 * torch.log1p(0.65 * torch.expm1(graph))
             + 1.00 * torch.log1p(0.32 * torch.expm1(fw))
             + 0.35 * torch.log1p(0.30 * torch.expm1(near))
             + 0.41 * torch.log1p(0.30 * torch.expm1(rev))
             + 0.35 * torch.log1p(0.38 * torch.expm1(same)))
    return (edges + (0.88 if music else 1.15) * pop
            + (2.50 if music else 2.15) * title + 0.95 * desc
            + 1.15 * attrs + 1.10 * net)
