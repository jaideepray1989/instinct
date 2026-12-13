import torch

def score(trial, domain, family, f):
    n = f["neural"]
    z = (n - n.mean(1, keepdim=True)) / n.std(1, keepdim=True).clamp_min(0.001)
    z = z.clamp(-3, 4)
    fw, rv, rec = f["forward"], f["reverse"], f["recent"]
    g, sd = f["graph"], f["same_day"]
    pop = f["pop"]
    title = 0.5 * f["title"] + 0.5 * f["decay"]
    desc = f["desc_c"]
    if domain == "instruments":
        text = 1.45 * title + 1.15 * f["title_c"] + 0.70 * desc
        match = 0.9 * f["category"] + 1.5 * f["brand"]
    else:
        text = 1.0 * title + 0.8 * f["title_c"] + 1.2 * desc
        match = 1.3 * f["category"] + 1.8 * f["brand"]
    if trial == 1:
        edges = 1.15 * g + 0.23 * fw + 0.16 * rec + 0.09 * rv + 0.16 * sd
        return 0.23 * z + 0.78 * pop + edges + text + match
    if trial == 2:
        pooled = torch.log1p(0.18 * fw.expm1() + 0.12 * rec.expm1() +
                             0.1 * rv.expm1() + 0.12 * sd.expm1())
        return 0.10 * z + 1.13 * pop + 1.75 * g + 0.82 * pooled + 0.4 * text + 0.6 * match
    edges = 0.55 * g + 0.38 * fw + 0.31 * rec + 0.07 * rv + 0.10 * sd
    return 0.35 * z + 0.55 * pop + edges + 1.95 * text + 1.45 * match
