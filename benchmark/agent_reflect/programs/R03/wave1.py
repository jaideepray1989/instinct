import torch

def score(trial, domain, family, f):
    music = domain == "music"
    desc = f["desc_c"]
    if trial == 1:
        return f["base"] + (3.5 if music else 2.5)*desc

    z = f["neural"]
    z = (z - z.mean(dim=1,keepdim=True))/z.std(dim=1, keepdim=True).clamp_min(.1)
    if trial == 2:
        # Shrink isolated links, keep text and popularity as independent priors.
        forward = torch.log1p(.38 * torch.expm1(f["forward"]))
        prior = .74*f["pop"] + .38*z
        text = 3.5*f["title"] + 2.*f["title_c"] + (4.2 if music else 2.0)*desc
        return prior + 1.35*forward + text + .45*f["category"]

    # Pool evidence for related products before log compression.
    pairs = torch.log1p(.58*torch.expm1(f["forward"]) + .28*torch.expm1(f["reverse"])
                        + .14*torch.expm1(f["same_day"]) + .85*torch.expm1(f["graph"]))
    prior = .65*f["pop"] + .42*z
    text = 1.8*f["title"] + 1.1*f["title_c"] + (2.5 if music else 1.3)*desc
    return prior + 1.7*pairs + text
