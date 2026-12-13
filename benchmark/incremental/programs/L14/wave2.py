import torch

def score(trial, domain, family, f):
    music = domain == "music"
    x = f["neural"]
    z = ((x-x.mean(1,keepdim=True))/x.std(1,keepdim=True).clamp_min(0.05)).clamp(-4,4)
    title = 0.45*f["title_c"] + 0.2*f["title"] + 0.35*f["decay"]
    content = (2.6 if music else 3.6)*title + (4.0 if music else 1.7)*f["desc_c"]
    content = content + (1.65 if music else 0.65)*f["category"] + (2.1 if music else 1.3)*f["brand"]
    F,R,G,S,P = f["forward"],f["reverse"],f["graph"],f["same_day"],f["pop"]
    directed = 0.58*F + 0.42*f["recent"]
    undirected = torch.log1p(torch.expm1(F) + 0.7*torch.expm1(R) + 0.55*torch.expm1(S))
    if trial == 4:
        if music:
            return 0.18*z + 0.40*P + 1.47*G + 0.48*undirected + 0.26*directed + 0.63*content
        return 0.21*z + 1.24*P + 1.42*G + 0.52*undirected + 0.19*directed + 0.21*content
    if trial == 5:
        # Give repeated co-reviews more influence and reduce the contribution of isolated edges.
        mass = 0.50*torch.expm1(F) + 0.35*torch.expm1(f["recent"]) + 0.50*torch.expm1(R) + 0.55*torch.expm1(S)
        pooled = torch.log1p((mass + 4*torch.expm1(G))/7)
        if music:
            return 0.23*z + 0.44*P + 1.87*pooled + 0.19*directed + 0.65*content + 1.20*f["desc_c"]
        return 0.17*z + 0.87*P + 2.1*pooled + 0.15*directed + 0.35*content
    if music:
        return 0.18*z + 0.51*P + 0.60*G + 0.78*undirected + 0.39*directed + 0.72*content + 0.30*S
    return 0.15*z + 0.81*P + 0.76*G + 0.89*undirected + 0.30*directed + 0.18*S + 0.24*content
