import torch


def score(trial, domain, family, f):
    music = domain == "music"
    net = f["neural"]
    z = ((net - net.mean(1, keepdim=True)) /
         net.std(1, keepdim=True, unbiased=False).clamp_min(1e-5)).clamp(-4, 4)
    fw, rv, near = f["forward"], f["reverse"], f["recent"]
    g, day = f["graph"], f["same_day"]
    title, tc, dc = f["title"], f["title_c"], f["desc_c"]
    pop, cat, brand = f["pop"], f["category"], f["brand"]
    n = (f["length"] - 1).clamp(0, 4) / 4
    if trial == 4:
        # Preserve agreement between directions. Reduce the net weight for
        # families that did worse with a larger learned component.
        net_weight = {"gr": 0.27, "slm": 0.12, "dnn": 0.105}[family]
        pair = torch.log1p(torch.expm1(fw) + 0.82 * torch.expm1(rv)
                           + 0.56 * torch.expm1(day))
        links = (1.14 * pair + 0.23 * torch.minimum(fw, rv)
                 + 0.19 * near + 1.56 * g)
        if music:
            side = (0.88 * title + 0.69 * tc + 2.35 * dc
                    + 2.15 * dc.clamp_min(0).square() + 0.94 * cat.sqrt()
                    + 1.1 * brand.sqrt())
        else:
            side = (0.88 * title + 0.72 * tc + 0.80 * dc
                    + 0.80 * cat.sqrt() + 1.40 * brand.sqrt())
        return links + side + (0.75 if music else 0.93) * pop + net_weight * z

    if trial == 5:
        # Put most weight on co-reviews, which discount reviewers who
        # link many items. Use temporal counts as a smaller correction.
        pair = torch.log1p(torch.expm1(fw) + 0.84 * torch.expm1(rv)
                           + 0.68 * torch.expm1(day))
        links = 2.85 * g + 0.64 * pair + 0.20 * near + 0.16 * fw
        if music:
            side = (0.58 * title + 0.55 * tc + 1.68 * dc + 0.71 * cat
                    + 0.9 * brand + 0.67 * pop)
        else:
            side = (0.50 * title + 0.35 * tc + 0.50 * dc + 0.58 * cat
                    + 1.15 * brand + 1.14 * pop)
        return links + side + (0.15 if family == "gr" else 0.08) * z

    # Pool recency and direction in count space. The short window gains
    # weight as it becomes distinct from the full history. Blend with
    # inverse-degree edges before taking the log to allow substitution.
    short = 0.18 + 0.32 * n
    seq = ((1.0 - short) * torch.expm1(fw) + short * torch.expm1(near)
           + 0.40 * torch.expm1(rv) + 0.26 * torch.expm1(day))
    links = (1.98 * torch.log1p(0.59 * seq + 2.5 * torch.expm1(g))
             + 0.36 * fw + 0.52 * g + 0.18 * torch.minimum(fw, rv))
    text = title + 0.55 * n * (f["decay"] - title)
    positive_desc = dc.clamp_min(0)
    if music:
        side = (1.43 * text + 1.15 * tc + 3.35 * positive_desc
                + 2.90 * positive_desc.square() + 1.53 * cat.sqrt()
                + 1.41 * brand.sqrt() + 1.02 * pop)
    else:
        side = (1.03 * text + 0.57 * tc + 1.04 * positive_desc
                + 0.76 * cat + 1.73 * brand.sqrt() + 1.28 * pop)
    weight = {"gr": 0.38, "slm": 0.22, "dnn": 0.18}[family]
    return links + side + weight * z
