import torch

def score(trial, domain, family, f):
    music = domain == "music"
    neural = f["neural"]
    z = ((neural - neural.mean(1, keepdim=True)) /
         neural.std(1, keepdim=True).clamp_min(.01)).clamp(-3., 3.)
    forward = torch.expm1(f["forward"])
    recent = torch.expm1(f["recent"])
    reverse = torch.expm1(f["reverse"])
    graph = torch.expm1(f["graph"])
    same = torch.expm1(f["same_day"])
    pooled = .8*forward + .4*recent + .8*reverse + same + 5*graph
    text = (2*f["title"] + 1.3*f["decay"] + 2.4*f["title_c"] +
            1.4*f["desc_c"] + .5*f["desc"])
    match = (1.15 if music else .9)*f["category"] + (1.4 if music else 1.1)*f["brand"]
    collab = 1.2*torch.log1p(.52*pooled) + .42*f["graph"] + .22*f["forward"]
    if trial == 4:
        return collab + 1.65*f["pop"] + .11*z + .38*text + .55*match
    if trial == 5:
        return 1.48*collab + 1.1*f["pop"] + .11*z + .38*text + .55*match
    # Give more weight to repeated transitions and less to isolated co-reviews.
    future = torch.log1p(.38*forward + .22*recent)
    support = torch.log1p(.075*pooled)
    return (1.18*support + .72*future + .52*f["graph"] + 1.02*f["pop"] +
            .055*z + .20*text + .32*match)
