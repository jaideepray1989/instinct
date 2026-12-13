import torch


def score(trial, domain, family, f):
    music = domain == "music"
    raw = f["neural"]
    z = (raw - raw.mean(dim=1, keepdim=True)) / (
        raw.std(dim=1, keepdim=True, unbiased=False) + 1e-5
    )
    learned = 2.5 * torch.tanh(z * 0.4)
    strength = {"gr": 0.16, "slm": 0.21, "dnn": 0.20}[family]
    pop = f["pop"]
    fw, rev = f["forward"], f["reverse"]
    near, same, graph = f["recent"], f["same_day"], f["graph"]
    title = 0.44 * f["title_c"] + 0.32 * f["title"] + 0.24 * f["decay"]
    desc = f["desc_c"]
    attrs = ((0.55 if music else 0.65) * f["category"]
             + (1.3 if music else 0.65) * f["brand"])
    if trial == 1:
        edges = (1.25 * graph + 0.53 * fw + 0.24 * rev
                 + 0.29 * same + 0.18 * near)
        text = (2.25 if music else 1.95) * title + 0.80 * desc
        return (edges + (0.94 if music else 1.07) * pop
                + text + attrs + strength * learned)

    # Reconstruct the summed edge weights. The views share many events.
    neighbor = torch.expm1(graph)
    direct = torch.expm1(fw)
    backward = torch.expm1(rev)
    together = torch.expm1(same)
    latest = torch.expm1(near)
    if trial == 2:
        evidence = (4.5 * neighbor + direct + 0.50 * backward
                    + 0.75 * together + 0.45 * latest)
        content = (3.85 * title + 1.45 * desc + 1.25 * attrs
                   + 0.40 * f["desc"])
        return (torch.log1p(evidence) + content
                + (0.68 if music else 0.81) * pop + 1.65 * strength * learned)

    # Restore some target mass removed by the geometric normalization.
    scale = torch.exp(0.24 * (pop - 2.0))
    support = 7.0 * neighbor + 0.68 * direct + 0.35 * backward
    support = support + 0.6 * together + 0.37 * latest
    collaborative = 1.14 * torch.log1p(scale * support)
    return (collaborative + (1.05 if music else 1.16) * pop
            + 1.10 * title + 0.34 * desc + 0.43 * attrs
            + 0.55 * strength * learned)
