import torch


def score(trial, domain, family, f):
    neural = f["neural"]
    fo, rec, rev = f["forward"], f["recent"], f["reverse"]
    g, sd, pop = f["graph"], f["same_day"], f["pop"]
    title = 0.38 * f["title"] + 0.45 * f["title_c"] + 0.17 * f["decay"]
    desc = f["desc_c"] + 0.10 * f["desc"]
    cat, brand = f["category"], f["brand"]
    if domain == "instruments":
        pairs = torch.log1p(0.82 * fo.expm1() + 0.45 * rec.expm1() +
                            0.48 * rev.expm1() + 0.32 * sd.expm1() +
                            4.0 * g.expm1())
        text = 2.55 * title + 1.15 * desc
        meta = 1.1 * cat + 0.65 * brand
        if trial == 4:
            # Test whether stronger popularity continues to help.
            return 0.17 * neural + 1.27 * pop + 1.45 * pairs + text + meta
        if trial == 5:
            # Broadly useful accessories may differ from the earlier items.
            return 0.09 * neural + 1.55 * pop + 1.2 * pairs + 0.62 * text + 0.37 * meta
        # Use graph edges to rank similar substitutes and complements. Trust
        # a brand match more when the previous items are from that brand.
        return (0.10 * neural + 0.96 * pop + 1.1 * pairs + 0.45 * g +
                0.25 * rec + 1.15 * text + 0.42 * cat + 1.1 * brand.square())

    text = 3.3 * title + 1.75 * desc
    meta = 0.9 * cat + 0.8 * brand
    if trial == 4:
        # Keep the additive graph and increase the item prior.
        collab = 0.62 * fo + 0.24 * rec + 0.48 * rev + 0.24 * sd + 1.8 * g
        return 0.14 * neural + 1.24 * pop + collab + 0.62 * (text + meta)
    if trial == 5:
        # Favor recent transitions, with more weight on fresh title matches.
        collab = 0.71 * fo + 0.63 * rec + 0.34 * rev + 0.12 * sd + 1.18 * g
        return (0.10 * neural + 0.81 * pop + collab + 0.92 * text +
                1.25 * f["decay"] + 0.80 * meta)
    # Emphasize long-range reviewer links and allow both directions to help.
    collab = 0.40 * fo + 0.21 * rec + 0.42 * rev + 0.32 * sd + 2.95 * g
    return 0.075 * neural + 0.84 * pop + collab + 0.47 * text + 0.39 * meta
