import torch

def score(trial, domain, family, f):
    n = f["neural"]
    z = ((n - n.mean(1, keepdim=True)) / n.std(1, keepdim=True).clamp_min(0.001)).clamp(-3, 4)
    fw, rv, rec = f["forward"], f["reverse"], f["recent"]
    g, sd, p = f["graph"], f["same_day"], f["pop"]
    t, tc, dt, dc = f["title"], f["title_c"], f["decay"], f["desc_c"]
    c, b = f["category"], f["brand"]
    if domain == "instruments":
        if trial == 4:
            text = 0.95 * dt + 0.45 * t + 1.1 * tc + 0.54 * dc
            edges = 0.95 * g + 0.28 * fw + 0.22 * rec + 0.05 * rv + 0.08 * sd
            return 0.19 * z + 0.91 * p + text + edges + 0.9 * c + 1.35 * b
        if trial == 5:
            text = 0.65 * dt + 0.8 * tc + 0.4 * dc
            edges = 0.64 * g + 0.15 * fw + 0.12 * rec + 0.11 * sd
            return 0.15 * z + 1.0 * p + text + edges + 1.55 * c + 1.65 * b
        # Give repeated links more weight than isolated matches.
        edges = torch.log1p(0.63 * g.expm1() + 0.10 * fw.expm1() +
                            0.06 * rec.expm1() + 0.06 * rv.expm1() + 0.07 * sd.expm1())
        text = 0.8 * dt + 0.85 * t + 1.3 * tc + 0.82 * dc
        return 0.28 * z + 0.85 * p + 2.05 * edges + text + 0.6 * c + 1.7 * b
    if trial == 4:
        text = 1.45 * dt + 0.66 * t + 1.65 * tc + 2.35 * dc
        edges = 0.65 * g + 0.38 * fw + 0.37 * rec + 0.06 * rv + 0.09 * sd
        return 0.19 * z + 0.47 * p + text + edges + 1.95 * c + 2.5 * b
    if trial == 5:
        text = 0.95 * dt + 0.5 * t + 1.25 * tc + 1.5 * dc
        edges = 0.89 * g + 0.68 * fw + 0.53 * rec + 0.10 * rv + 0.14 * sd
        return 0.18 * z + 0.31 * p + text + edges + 1.15 * c + 1.65 * b
    text = 0.8 * dt + 0.73 * tc + 3.5 * dc + 0.45 * f["desc"]
    edges = 1.4 * g + 0.22 * fw + 0.22 * rec + 0.19 * rv + 0.34 * sd
    return 0.26 * z + 0.66 * p + text + edges + 2.6 * c + 3.25 * b
