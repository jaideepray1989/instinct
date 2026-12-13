import torch

def score(trial, domain, family, f):
    n = f['neural']
    z = (n-n.mean(1,keepdim=True))/n.std(1,keepdim=True).clamp_min(1e-5)
    z = z.clamp(-3., 4.)
    title = .46*f['title']+.38*f['title_c']+.16*f['decay']
    semantics = (3.6*title + 1.1*f['desc_c'] + 1.25*f['brand'] + .65*f['category'])
    # Pool pair evidence before taking logs to avoid counting a single link repeatedly.
    links = (.5*f['forward'].expm1() + .24*f['recent'].expm1() +
             .28*f['reverse'].expm1() + .46*f['same_day'].expm1() +
             1.5*f['graph'].expm1())
    collab = .68*links.log1p() + .22*f['forward'] + .28*f['graph']
    if trial == 1:
        return collab + semantics + .55*f['pop'] + .32*z
    if trial == 2:
        return .7*collab + 1.8*semantics + .2*f['pop'] + .18*z
    return 1.25*collab + .34*semantics + .98*f['pop'] + .26*z
