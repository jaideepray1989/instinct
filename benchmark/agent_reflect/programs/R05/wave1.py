import torch


def score(trial, domain, family, f):
    music = domain == "music"
    net = f["neural"]
    fw, rev, rec = f["forward"], f["reverse"], f["recent"]
    graph, same = f["graph"], f["same_day"]
    pop = f["pop"]
    title = 0.5 * f["title"] + 0.5 * f["title_c"]
    desc = f["desc_c"]
    brand, cat = f["brand"], f["category"]
    if trial == 1:
        pair = 0.68 * fw + 0.24 * rec + 0.38 * rev + 0.92 * graph + 0.24 * same
        text = 3.0 * title + 1.35 * desc + 1.0 * f["decay"]
        meta = (1.5 if music else 0.85) * brand + (0.45 if music else 0.8) * cat
        return 0.55 * net + pair + text + meta + 0.57 * pop
    if trial == 2:
        # Pool evidence from either direction on the original count scale.
        union = torch.log1p(fw.expm1() + rev.expm1() + 0.65 * same.expm1())
        pair = 0.52 * union + 0.17 * rec + 2.35 * graph
        text = 1.45 * title + 0.75 * desc + 0.6 * f["decay"]
        return 0.16 * net + pair + text + 0.6 * brand + 0.32 * cat + 0.92 * pop
    # Favor title agreement with the most recent product and centered text.
    text = 3.4 * f["title_c"] + 3.3 * f["decay"] + 2.65 * desc
    pair = 0.38 * fw + 0.35 * rec + 0.14 * rev + 0.7 * graph + 0.13 * same
    meta = (1.85 if music else 1.25) * brand + 1.15 * cat
    return 0.28 * net + pair + text + meta + 0.72 * pop
