import torch


def score(trial, domain, family, f):
    music = domain == "music"
    logits = f["neural"]
    residual = logits - logits.mean(dim=1, keepdim=True)
    neural = residual / (0.16 + residual.square().mean(dim=1, keepdim=True)).sqrt()
    neural = 4.0 * torch.tanh(neural / 4.0)
    fw, rc, rv = f["forward"], f["recent"], f["reverse"]
    graph, day = f["graph"], f["same_day"]
    title, desc = f["title_c"], f["desc_c"]
    cat, brand = f["category"], f["brand"]
    pop = f["pop"]

    if trial == 1:
        # Adjacent reviews are usually present in several edge tables.
        # Pool the counts so a single observation is not multiplied.
        edges = (0.46 * fw.expm1() + 0.16 * rc.expm1()
                 + 0.23 * rv.expm1() + 0.13 * day.expm1()
                 + 0.95 * graph.expm1()).log1p()
        text = ((2.1 if music else 2.8) * title + 1.2 * f["decay"]
                + (2.25 if music else 1.1) * desc)
        meta = (0.95 if music else 0.55) * cat.sqrt() + 0.80 * brand.sqrt()
        return (edges + 0.54 * pop + text + meta
                + (0.24 if family == "slm" else 0.19) * neural)

    if trial == 2:
        # Prefer neighbors connected through smaller sets of reviews.
        edges = (1.25 * graph + 0.41 * fw + 0.20 * rc
                 + 0.20 * rv + 0.13 * day)
        text = 1.45 * title + (1.55 if music else 0.70) * desc
        return (edges + text + 0.83 * pop + 0.45 * cat
                + 0.60 * brand + 0.12 * neural)

    # A match to an uncommon category carries more information.
    cat_weight = (1.0 + 12.0 * cat.mean(dim=1, keepdim=True)).rsqrt()
    meta = 1.6 * cat_weight * cat.sqrt() + 1.30 * brand.sqrt()
    text = (4.4 * title + 2.25 * f["decay"] + 0.85 * f["title"]
            + (3.7 if music else 1.85) * desc)
    edges = (0.54 * fw + 0.17 * rc + 0.24 * rv
             + 0.46 * graph + 0.16 * day)
    return (text + meta + edges + 0.28 * pop
            + (0.30 if family == "gr" else 0.42) * neural)
