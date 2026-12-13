import torch


def centered(x):
    return x - x.mean(dim=1, keepdim=True)


def standardized(x):
    x = centered(x)
    return (x / (x.square().mean(dim=1, keepdim=True) + 1e-6).sqrt()).clamp(-4, 4)


def score(trial, domain, family, f):
    music = domain == "music"
    neural = centered(f["neural"])
    pop = centered(f["pop"])
    net_weight = {"gr": 0.31, "slm": 0.39, "dnn": 0.43}[family]

    graph, forward = f["graph"], f["forward"]
    recent, reverse, same = f["recent"], f["reverse"], f["same_day"]
    title, desc = f["title_c"], f["desc_c"]
    brand, cat = f["brand"], f["category"]

    if trial == 1:
        links = ((1.35 if music else 1.02) * graph + 0.39 * forward
                 + 0.22 * recent + 0.24 * reverse + 0.28 * same)
        text = ((1.55 if music else 2.4) * f["title"] + 1.25 * title
                + 0.75 * desc + (1.35 if music else 0.80) * brand
                + (0.65 if music else 1.05) * cat)
        return (links + text + (0.74 if music else 0.88) * pop
                + net_weight * standardized(neural))

    # Isolate network variation beyond the linear trend in log counts.
    slope = (neural * pop).mean(dim=1, keepdim=True) / (
        pop.square().mean(dim=1, keepdim=True) + 1e-5)
    residual = standardized(neural - slope * pop)

    if trial == 2:
        # Work in the original normalized edge units before compressing.
        evidence = (0.57 * torch.expm1(graph) + 0.070 * torch.expm1(forward)
                    + 0.042 * torch.expm1(recent) + 0.050 * torch.expm1(reverse)
                    + 0.047 * torch.expm1(same))
        links = (1.96 if music else 1.43) * torch.log1p(evidence)
        prior = (1.07 if music else 1.19) * pop + net_weight * residual
        return (prior + links + 1.25 * f["title"] + 0.86 * title + 0.55 * desc
                + (0.53 if music else 0.89) * cat + 0.8 * brand)

    # A missing description should give no bonus or penalty.
    observed = (f["desc"] != 0).float()
    typical = f["desc"].sum(dim=1, keepdim=True) / observed.sum(
        dim=1, keepdim=True).clamp_min(1)
    description = f["desc"] - observed * typical
    titles = (1.9 * f["title"] + 1.65 * f["decay"] + 2.4 * title)
    agreement = torch.minimum(title.relu(), desc.relu())
    content = ((0.74 if music else 1.0) * titles + 1.05 * description
               + 1.18 * desc + 1.55 * agreement
               + (1.25 if music else 0.88) * brand.sqrt()
               + (0.84 if music else 1.20) * cat.sqrt())
    links = ((1.02 if music else 0.71) * graph + 0.26 * forward
             + 0.23 * recent + 0.15 * reverse + 0.15 * same)
    return content + links + 0.86 * pop + 0.82 * net_weight * residual
