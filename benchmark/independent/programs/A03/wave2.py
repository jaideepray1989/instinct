import torch


def centered(x):
    return x - x.mean(dim=1, keepdim=True)


def score(trial, domain, family, f):
    music = domain == "music"
    neural = centered(f["neural"])
    net = (neural / (neural.square().mean(dim=1, keepdim=True)
                     + 1e-6).sqrt()).clamp(-4, 4)
    # Preserve more of the neural signal on the strongest local family.
    strength = ({"gr": 0.43, "slm": 0.25, "dnn": 0.24} if music else
                {"gr": 0.23, "slm": 0.39, "dnn": 0.24})[family]
    prior = strength * net
    pop = centered(f["pop"])
    graph, forward = f["graph"], f["forward"]
    recent, reverse, same = f["recent"], f["reverse"], f["same_day"]
    title, desc = f["title_c"], f["desc_c"]
    brand, cat = f["brand"], f["category"]

    if trial == 4:
        # Keep additive link channels. The much stronger popularity prior
        # in trial 2 was competitive only in the smaller catalog.
        links = (0.39 * forward + 0.22 * recent + 0.24 * reverse
                 + 0.28 * same + (1.46 if music else 1.02) * graph)
        if music:
            content = (1.45 * f["title"] + 1.13 * title + 1.22 * desc
                       + 1.25 * brand + 0.85 * cat)
            return links + prior + 0.55 * pop + content
        content = (1.38 * f["title"] + 0.82 * title + 0.46 * desc
                   + 0.65 * brand + 0.81 * cat)
        return links + prior + 1.24 * pop + content

    if trial == 5:
        # A prolific reviewer creates many pair edges but contributes
        # little to graph. Favor overlap from users with shorter histories.
        links = (1.96 * graph + 0.20 * forward + 0.17 * recent
                 + 0.12 * reverse + 0.16 * same)
        # Allow exceptional semantic matches a larger effect than ordinary
        # matches. A missing description contributes zero to both terms.
        semantic = (1.42 * f["title"] + 1.10 * title + 0.69 * desc
                    + 1.55 * title.relu().square() + 1.75 * desc.relu().square())
        content = (semantic + (1.39 if music else 0.72) * brand
                   + (0.74 if music else 0.96) * cat)
        return links + content + prior + (0.78 if music else 1.15) * pop

    # For directional evidence, reward a forward link more if there is
    # little evidence in the opposite direction. Co-reviews on a single
    # date contribute via graph only, with no separate direction bonus.
    direction = (forward - reverse).clamp(-1.3, 1.3)
    links = ((1.22 if music else 1.04) * graph + 0.64 * forward
             + 0.33 * recent + 0.18 * reverse + 0.26 * direction)
    content = (1.73 * f["title"] + 1.07 * title + 0.84 * desc
               + (1.30 if music else 0.72) * brand + 0.89 * cat)
    return links + content + prior + (0.73 if music else 1.08) * pop
