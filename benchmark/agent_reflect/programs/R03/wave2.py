import torch

def score(trial, domain, family, f):
    music = domain == "music"
    z = f["neural"]
    z = (z-z.mean(dim=1,keepdim=True))/z.std(dim=1, keepdim=True).clamp_min(.1)
    forward = torch.expm1(f["forward"])
    reverse = torch.expm1(f["reverse"])
    same_day = torch.expm1(f["same_day"])
    graph = torch.expm1(f["graph"])
    title = .6*f["title"] + .4*f["title_c"]
    pop = f["pop"]
    desc = f["desc_c"]
    if trial == 4:
        # Rebalance toward reviewer links independent of chronological direction.
        pairs = torch.log1p(.24*forward + .14*reverse + .06*same_day + 3.8*graph)
        content = 2.6*title + 3.8*desc if music else 1.8*title
        return .77*pop + .17*z + 1.75*pairs + content
    if trial == 5:
        # Raise the prior for common items and discount isolated connections.
        pairs = torch.log1p(.29*forward + .16*reverse + .07*same_day + 1.05*graph)
        content = 2.2*title + 4.6*desc if music else 1.3*title + .25*desc
        return .98*pop + .13*z + 1.55*pairs + content + .65*f["category"]

    # Strong neighborhood estimate with limited influence from popularity
    # and additional weight on text matches above the noise floor.
    pairs = torch.log1p(.68*forward + .36*reverse + .20*same_day + 1.8*graph)
    content = 1.55*title + (2.35*desc if music else .55*desc)
    strong = 1.5*torch.relu(f["title_c"] - .24)
    if music:
        strong = strong + 2.5*torch.relu(desc - .20)
    return .66*pop + .11*z + 2.05*pairs + content + strong
