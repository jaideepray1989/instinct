import torch


def score(trial, domain, family, f):
    music = domain == "music"
    neural = f["neural"]
    fo = f["forward"]
    re = f["recent"]
    rev = f["reverse"]
    sd = f["same_day"]
    g = f["graph"]
    pop = f["pop"]
    title = 0.38 * f["title"] + 0.45 * f["title_c"] + 0.17 * f["decay"]
    desc = f["desc_c"] + 0.1 * f["desc"]
    cat, br = f["category"], f["brand"]
    meta = (0.9 * cat + 0.8 * br) if music else (1.1 * cat + 0.65 * br)
    text = (3.3 * title + 1.75 * desc) if music else (2.55 * title + 1.15 * desc)
    if trial == 1:
        # Pool pair counts in the original scale. Avoid treating overlapping
        # graph definitions as independent evidence.
        pairs = torch.log1p(0.82 * fo.expm1() + 0.45 * re.expm1() +
                            0.48 * rev.expm1() + 0.32 * sd.expm1() +
                            4.0 * g.expm1())
        return 0.22 * neural + 0.82 * pop + 1.45 * pairs + text + meta
    if trial == 2:
        # Emphasize reviewer overlap and agreement of different pair signals.
        collab = 0.62 * fo + 0.24 * re + 0.48 * rev + 0.24 * sd + 1.8 * g
        return 0.14 * neural + 0.73 * pop + collab + 0.62 * (text + meta)
    # Prioritize topical similarity, with a mild directional bias.
    collab = 0.69 * fo + 0.30 * re + 0.25 * rev + 0.13 * sd + 0.75 * g
    return 0.48 * neural + 0.34 * pop + collab + 1.55 * text + 1.32 * meta
