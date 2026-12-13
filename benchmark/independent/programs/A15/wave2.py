import torch


def score(trial, domain, family, f):
    music = domain == "music"
    net = f["neural"]
    z = (net - net.mean(1, keepdim=True)) / net.std(
        1, keepdim=True, unbiased=False
    ).clamp_min(1e-5)
    learned = {"gr": 0.21, "slm": 0.17, "dnn": 0.12}[family] * z.clamp(-4, 4)

    fw, rev, near = f["forward"], f["reverse"], f["recent"]
    day, g, p = f["same_day"], f["graph"], f["pop"]
    a, b, d = torch.expm1(fw), torch.expm1(rev), torch.expm1(day)
    cat, brand = f["category"], f["brand"]
    title, tc, dc = f["title"], f["title_c"], f["desc_c"]
    topic = (1.05 * title + 0.92 * tc + 1.18 * dc
             + (0.98 if music else 0.66) * cat.sqrt() + 1.10 * brand.sqrt())

    if trial == 4:
        # Partially undo candidate-frequency normalization before compressing
        # evidence. Rare items need more than one weak association to rank.
        freq = torch.exp(0.32 * (p - 2.2))
        pair = torch.log1p((a + 0.82 * b + 0.65 * d) * freq)
        graph = torch.log1p(torch.expm1(g) * freq)
        links = (0.78 * pair + 0.24 * (pair - 1.3).clamp_min(0)
                 + 0.19 * torch.minimum(fw, rev) + 0.20 * near
                 + (1.53 if music else 1.33) * graph)
        return links + topic + 0.76 * p + 0.74 * learned

    if trial == 5:
        # Compare all-history shared reviewers with the much shorter
        # transition windows. Give less weight to the order of reviews.
        pair = torch.log1p(0.80 * a + 0.67 * b + 0.65 * d)
        links = 2.18 * g + 0.46 * pair + 0.12 * near
        # Very close semantic neighbors can identify a series or artist.
        tight = 1.5 * dc.clamp_min(0).square() + 1.2 * tc.clamp_min(0).square()
        return links + 0.93 * p + topic + tight + learned

    # Prefer transitions from the most recent items. Credit reverse edges
    # primarily when there is also evidence for the forward direction.
    back = torch.log1p(0.70 * b + 0.54 * d)
    pairs = 0.70 * torch.maximum(fw, 0.63 * back) + 0.25 * torch.minimum(fw, back)
    links = pairs + 0.48 * near + 0.76 * g
    content = (1.04 if music else 0.62) * topic
    return links + 0.82 * p + content + 1.08 * learned
