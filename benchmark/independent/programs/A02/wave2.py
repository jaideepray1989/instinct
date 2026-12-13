import torch


def score(trial, domain, family, f):
    music = domain == "music"
    raw = f["neural"]
    z = raw - raw.mean(1, keepdim=True)
    z = z / (0.16 + z.square().mean(1, keepdim=True)).sqrt()
    neural = 4.0 * torch.tanh(z / 4.0)
    fw, recent, rev = f["forward"], f["recent"], f["reverse"]
    graph, day, pop = f["graph"], f["same_day"], f["pop"]
    title, desc = f["title_c"], f["desc_c"]
    cat, brand = f["category"], f["brand"]

    if trial == 4:
        # Stronger support from low-degree reviewers and catalog frequency.
        # Keep the transition effect small when several edge tables agree.
        edges = (1.65 * graph + 0.38 * fw + 0.18 * recent
                 + 0.13 * rev + 0.12 * day)
        content = (1.12 * title + (1.20 if music else 0.50) * desc
                   + 0.35 * cat + 0.42 * brand)
        return (edges + (1.15 if music else 1.32) * pop + content
                + (0.10 if family == "gr" else 0.065) * neural)

    if trial == 5:
        # Test whether directional transitions predict the next date better
        # than using separate bonuses for tied and reverse observations.
        ordered = 0.78 * fw + 0.40 * recent
        text = (1.50 * title + (1.55 if music else 0.68) * desc
                + 0.40 * f["decay"])
        return (1.12 * graph + ordered + 0.86 * pop + 0.52 * cat
                + 0.62 * brand + text
                + (0.20 if family == "gr" else 0.10) * neural)

    # Pool normalized counts. The popularity prior in these units scales
    # as sqrt(count) since the edge features already divide by sqrt(count).
    # Longer histories provide more opportunities to observe a random edge.
    mass = (graph.expm1() + 0.105 * fw.expm1()
            + 0.055 * recent.expm1() + 0.045 * rev.expm1()
            + 0.05 * day.expm1())
    prior = 0.18 + (0.042 * f["length"]) * (0.5 * pop).exp()
    collab = (mass + prior).log() + 0.40 * pop
    text = 0.73 * title + (0.74 if music else 0.28) * desc
    return collab + text + 0.23 * cat + 0.33 * brand + 0.055 * neural
