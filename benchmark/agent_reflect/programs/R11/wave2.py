import torch


def score(trial, domain, family, f):
    music = domain == "music"
    z = f["neural"]
    z = (z - z.mean(1, keepdim=True)) / z.std(1, keepdim=True).clamp_min(.05)
    z = z.clamp(-3.5, 3.5)
    title = .65 * f["title_c"] + .35 * f["title"]
    forward, recent = f["forward"], f["recent"]
    reverse, graph = f["reverse"], f["graph"]
    pop, desc = f["pop"], f["desc_c"]
    if music and trial == 4:
        edges = (.72 * forward + .24 * recent + .48 * reverse + 1.20 * graph)
        return .44 * z + edges + .82 * pop + 4.3 * title + 3.65 * desc

    if not music and trial in (4, 5):
        # Separate graph evidence from popularity and direct transitions.
        prior = .22 * z + 1.20 * pop
        text = 2.65 * title + 1.10 * desc
        edges = .64 * forward + .22 * recent + .30 * reverse
        return prior + text + edges + (1.25 if trial == 5 else 0.) * graph

    if music and trial == 5:
        # Give forward evidence more weight than the reverse direction.
        edges = 1.03 * forward + .29 * recent + .22 * reverse + .72 * graph
        return .20 * z + edges + 1.14 * pop + 3.35 * title + 2.9 * desc

    # Pool overlapping relationships before the log to avoid stacking
    # rewards for the same edge. Use graph matches for additional support.
    directed = torch.log1p(.64 * torch.expm1(forward)
                           + .21 * torch.expm1(recent)
                           + .35 * torch.expm1(reverse))
    if music:
        return (.17 * z + 1.28 * directed + 1.48 * graph + .74 * pop
                + 2.8 * title + 2.85 * desc)
    return (.16 * z + .48 * directed + 1.45 * graph + .95 * pop
            + 2.15 * title + 1.25 * desc + .35 * f["category"])
