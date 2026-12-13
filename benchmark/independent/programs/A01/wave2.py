import torch


def score(trial, domain, family, f):
    music = domain == "music"
    logits = f["neural"]
    z = (logits - logits.mean(1, keepdim=True)) / logits.std(
        1, keepdim=True, unbiased=False
    ).clamp_min(0.05)
    learned = z.clamp(-4, 4)
    if music:
        learned = learned * (0.09 if family == "gr" else 0.04)
    else:
        learned = learned * (0.22 if family == "slm" else 0.07)

    pop = f["pop"]
    graph = f["graph"]
    a = torch.expm1(f["forward"])
    b = torch.expm1(f["reverse"])
    c = torch.expm1(f["recent"])
    s = torch.expm1(f["same_day"])
    title = 0.55 * f["title_c"] + 0.30 * f["title"] + 0.15 * f["decay"]
    desc = f["desc_c"]
    meta = (0.60 if music else 0.42) * f["category"] + 0.80 * f["brand"]
    if music:
        content = 1.20 * title + 1.10 * desc + 0.75 * meta
    else:
        content = 1.15 * title + 0.62 * desc + 0.70 * meta

    if trial == 4:
        # Test a weaker popularity prior and a more directional edge pool.
        pool = torch.log1p(a + 0.52 * c + 0.48 * b + 0.73 * s)
        if music:
            return 1.12 * graph + 0.84 * pool + 0.45 * pop + content + learned
        return 0.85 * graph + 0.77 * pool + 0.67 * pop + content + learned

    if trial == 5:
        # Inverse-degree weighting favors links from more selective reviewers.
        # Keep the first-round pool fixed while shifting weight to these links.
        pool = torch.log1p(a + 0.40 * c + 0.65 * b + 0.85 * s)
        if music:
            return 1.75 * graph + 0.40 * pool + 0.62 * pop + 0.83 * content + learned
        return 1.38 * graph + 0.38 * pool + 0.82 * pop + 0.88 * content + learned

    # Recover more of the count contrast for pairs with weak graph weights.
    # Favor agreement across the two text fields for very similar products.
    pool = torch.log1p(a + 0.32 * c + 0.86 * b + 1.15 * s)
    strong = torch.minimum(f["title_c"], desc).clamp_min(0.0).square()
    lift = torch.log1p(3.0 * torch.expm1(graph))
    if music:
        return (0.96 * lift + 0.94 * pool + 0.62 * pop
                + content + 1.10 * strong + learned)
    return (0.73 * lift + 0.82 * pool + 0.77 * pop
            + content + 0.65 * strong + learned)
