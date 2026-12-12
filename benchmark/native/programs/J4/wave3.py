import torch
import torch.nn.functional as F
from wave1 import Mix,counts
from wave2 import title

def build(domain,family,trial,train):
    p=train['pop'].float()
    music=domain=='music'
    movie=domain=='ml100k'
    a=counts(train,.85 if music else 1.)
    b=title(train)
    q=(p+2).sqrt()
    c=(1.65*a+.35*a.T if music else a+a.T)
    m=c/q[:,None]/q
    pop=(p+.5).log()
    if trial==11:
        return Mix(family,train,m*20+b*3,pop*.8,1,.8,.4),.006,'Strengthen collaborative similarity relative to title and retain partial direction for music.'
    if trial==12:
        adj=c/(p[:,None]+5)**.42/(p+5)**.68
        return Mix(family,train,adj*30+3*b,pop,1,.88,.35),.005,'Penalize common candidate matches and restore popularity separately.'
    if trial==13:
        strength=65 if movie else 13
        lift=(strength*c/(p[:,None]+3)/(p+3)).log1p()
        return Mix(family,train,lift*(2.2 if movie else 3)+3*b,pop*.85,1,.86,.4),.006,'Use logarithmic shrinkage on smoothed observed-to-expected pair frequency ratios.'
    if trial==14:
        r=torch.arange(len(p)).float()
        local=torch.exp(-(r[:,None]-r).abs()/30)
        return Mix(family,train,14*m+3*b+1.3*local,pop*.85,1,.84,.4),.006,'Test whether nearby catalog IDs share release periods or artist associations.'
    h=train['x']
    n=p.numel()
    r,i=(h>=0).nonzero(as_tuple=True)
    s=torch.zeros(len(h),n)
    s[r,h[r,i]]=1
    # Sparse history cross products for short catalogs and histories.
    if movie:
        s=s[::5]
    k=s.T@s
    d=k.diagonal().clone().clamp_min(1).sqrt()
    k=k/d[:,None]/d
    return Mix(family,train,m*10+b*3+7*k,pop*.85,1,.84,.4),.006,'Pool shared history occurrences to recover relationships between early items.'
