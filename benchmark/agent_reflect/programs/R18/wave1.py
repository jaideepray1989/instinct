import torch

def score(trial, domain, family, f):
    if trial == 1:
        return f["base"] + 1.15*f["reverse"] + 1.3*f["same_day"] + 1.1*f["graph"]
    music = domain == "music"
    net = f["neural"]
    net = (net-net.mean(1,keepdim=True))/net.std(1,keepdim=True).clamp_min(0.2)
    # Count each collaborative link once, with a bonus for additional support.
    other = torch.maximum(f["reverse"], f["same_day"])
    co = (torch.maximum(f["forward"],other) + .16*f["forward"]
          + .12*f["recent"] + .1*other + .52*f["graph"])
    metadata = (.85*f["category"] + (.8 if music else 1.6)*f["brand"])
    text = (2*f["title"] + 1.35*f["title_c"] + 1.1*f["decay"]
            + 1.15*f["desc"] + 1.25*f["desc_c"])
    if trial == 2:
        return .23*net + 1.55*co + .87*f["pop"] + metadata + (1.13 if music else .72)*text
    return .15*net + .75*co + 1.17*f["pop"] + 1.4*metadata + (1.8 if music else 1.3)*text
