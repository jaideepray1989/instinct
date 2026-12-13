import torch


def score(trial, domain, family, f):
    music = domain == "music"
    net = f["neural"]
    z = net - net.mean(dim=1, keepdim=True)
    scale = z.square().mean(dim=1, keepdim=True).sqrt().clamp_min(0.05)
    learned = 3.0 * torch.tanh(z / (3.0 * scale))
    fw, rec, rev = f["forward"], f["recent"], f["reverse"]
    day, g = f["same_day"], f["graph"]
    cat, brand, pop = f["category"], f["brand"], f["pop"]
    title, tc, dc, decay = f["title"], f["title_c"], f["desc_c"], f["decay"]
    hist = (5.0 / f["length"].clamp_min(1.0)).pow(0.17)

    if trial == 4:
        # Broader reviewer neighborhoods can bridge sparse transitions.
        # Give more weight to links backed by a strong reviewer overlap.
        graph = (2.75 if music else 2.15) * g + 0.28 * g.square()
        temporal = 0.65 * fw + 0.27 * rec + 0.48 * rev + 0.45 * day
        text = 1.05 * title + 1.42 * tc + 1.15 * dc + 0.45 * decay
        return (hist * (graph + temporal) + text + 0.52 * cat + 0.43 * brand
                + (0.76 if music else 0.83) * pop + 0.16 * learned)

    if trial == 5:
        # Partly restore the candidate frequency removed by normalization.
        # Use the first round's better form of edge aggregation per task.
        if music or family == "gr":
            temporal = 1.08 * fw + 0.42 * rec + 0.68 * rev + 0.62 * day
            links = hist * (temporal + (1.65 if music else 1.36) * g)
            return (links + 1.30 * title + 1.40 * tc + 1.05 * dc + 0.62 * decay
                    + 0.69 * cat + 0.43 * brand + 1.46 * pop + 0.17 * learned)
        pooled = (0.82 * fw.expm1() + 0.38 * rec.expm1()
                  + 0.60 * rev.expm1() + 0.52 * day.expm1()
                  + 2.15 * g.expm1())
        return (0.87 * net + 1.98 * torch.log1p(pooled) + 0.81 * pop
                + 2.75 * title + 1.62 * tc + 1.12 * dc + 1.05 * decay
                + 0.78 * cat + 0.64 * brand)

    # A recent transition usually also has a forward edge. Pool those two
    # as counts, and let reverse and same-date links add separate evidence.
    directed = torch.log1p(0.63 * fw.expm1() + 0.75 * rec.expm1())
    links = 1.65 * directed + 0.78 * rev + 0.69 * day + 1.03 * g
    # Favor a strong specific match over many weak text similarities.
    exact = (tc.clamp_min(0).square() + dc.clamp_min(0).square())
    text = 0.93 * title + 0.92 * tc + 0.68 * dc + 0.47 * decay + 2.25 * exact
    raw = 0.08 if music or family == "gr" else 0.46
    return (links + text + 0.52 * cat + 0.57 * brand + raw * net
            + (0.63 if music else 0.49) * pop + 0.12 * learned)
