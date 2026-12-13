import torch


def score(trial, domain, family, f):
    music = domain == "music"
    net = f["neural"]
    title = f["title"]
    tc = f["title_c"]
    dc = f["desc_c"]
    decay = f["decay"]
    cat = f["category"]
    brand = f["brand"]
    pop = f["pop"]
    fw = f["forward"]
    rev = f["reverse"]
    rec = f["recent"]
    day = f["same_day"]
    graph = f["graph"]

    if trial == 1:
        # Pool partly overlapping counts before taking a log. A recent
        # transition usually appears in the five-item window as well.
        edges = (0.76 * fw.expm1() + 0.36 * rec.expm1()
                 + 0.57 * rev.expm1() + 0.56 * day.expm1()
                 + (2.8 if music else 1.9) * graph.expm1())
        text = 3.0 * title + 1.7 * tc + 1.2 * decay + 1.25 * dc
        return (net + 1.67 * torch.log1p(edges) + text
                + 0.85 * cat + 0.65 * brand + 0.36 * pop)

    centered = net - net.mean(dim=1, keepdim=True)
    scale = centered.square().mean(dim=1, keepdim=True).sqrt().clamp_min(0.05)
    learned = 3.0 * torch.tanh(centered / (3.0 * scale))

    if trial == 2:
        # Discount a match when much of the catalog also matches.
        cat_lift = torch.log1p(cat / (0.065 + cat.mean(dim=1, keepdim=True)))
        brand_lift = torch.log1p(brand / (0.085 + brand.mean(dim=1, keepdim=True)))
        meta = (0.87 if music else 0.57) * cat_lift + 0.51 * brand_lift
        text = (2.0 * title + (4.8 if music else 3.7) * tc
                + (3.5 if music else 2.15) * dc + 2.0 * decay)
        # Give directional evidence diminishing returns where the
        # reviewer graph already explains the link.
        links = (0.59 * fw + 0.26 * rec + 0.29 * rev + 0.28 * day
                 + 0.84 * graph)
        return (text + meta + links + 0.55 * pop
                + (0.46 if family == "slm" else 0.34) * learned)

    # Sum log evidence across edge types to favor links supported
    # in several ways. Reduce the boost for a long query history.
    hist = (5.0 / f["length"].clamp_min(1.0)).pow(0.17)
    temporal = 0.90 * fw + 0.36 * rec + 0.62 * rev + 0.60 * day
    support = graph * (1.58 if music else 1.29)
    links = hist * (temporal + support)
    text = 1.35 * title + 1.65 * tc + 1.25 * dc + 0.65 * decay
    return (links + text + 0.73 * cat + 0.45 * brand
            + (0.92 if music else 0.79) * pop + 0.21 * learned)
