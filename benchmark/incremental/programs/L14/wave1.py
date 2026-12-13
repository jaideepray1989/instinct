import torch

def score(trial, domain, family, f):
    music = domain == "music"
    x = f["neural"]
    z = ((x-x.mean(1,keepdim=True))/x.std(1,keepdim=True).clamp_min(0.05)).clamp(-4,4)
    title = 0.45*f["title_c"] + 0.2*f["title"] + 0.35*f["decay"]
    content = (2.6 if music else 3.6)*title + (4.0 if music else 1.7)*f["desc_c"]
    content = content + (1.65 if music else 0.65)*f["category"] + (2.1 if music else 1.3)*f["brand"]
    F,R,G,S = f["forward"],f["reverse"],f["graph"],f["same_day"]
    directed = 0.58*F + 0.42*f["recent"]
    undirected = torch.log1p(torch.expm1(F) + 0.7*torch.expm1(R) + 0.55*torch.expm1(S))
    if trial == 1:
        return 0.40*z + 0.38*f["pop"] + 0.60*directed + 0.60*G + 0.42*undirected + content
    if trial == 2:
        return 0.25*z + 0.77*f["pop"] + 1.10*G + 0.78*undirected + 0.25*directed + 0.38*content
    return 0.45*z + 0.18*f["pop"] + 0.38*directed + 0.40*G + 0.20*undirected + 1.48*content
