import torch
from wave1 import Mix,counts
from wave2 import title

def build(domain,family,trial,train):
    p=train['pop'].float()
    music=domain=='music'
    movie=domain=='ml100k'
    i=trial-16
    if music:
        strength,semantic,bias,decay,direction,smooth=[
            (27,1,.8,.8,1.7,2),(22,0,.6,.92,1.55,1),
            (32,2,.85,.65,2,4),(21,1,.75,.88,1,2),
            (28,1,.7,.91,1.65,5)][i]
    elif movie:
        strength,semantic,bias,decay,direction,smooth=[
            (16,1,.85,.8,1,2),(19,2,.85,.65,1,8),
            (18,2,.85,.83,1.35,4),(21,2,.9,.88,1,16),
            (13,2,.85,.8,1,2)][i]
    else:
        strength,semantic,bias,decay,direction,smooth=[
            (10,2,.85,.86,1,2),(12,3,1,.7,1,3),
            (12,3,.85,.9,.55,3),(15,4,.85,.86,1,8),
            (11,3,.8,.92,1,2)][i]
    a=counts(train,.85 if music else 1.)
    q=(p+smooth).sqrt()
    m=strength*(direction*a+(2-direction)*a.T)/q[:,None]/q
    if semantic:
        m.add_(title(train),alpha=semantic)
    if movie and trial==20:
        h=train['x'][::10]
        r,c=(h>=0).nonzero(as_tuple=True)
        s=torch.zeros(len(h),len(p))
        s[r,h[r,c]]=1
        k=s.T@s
        d=k.diagonal().clone().clamp_min(1).sqrt()
        m.add_(k/d[:,None]/d,alpha=5)
    if trial==20 and not movie:
        m+=2*(title(train)-.22).relu()
    desc=f'Calibrate pair evidence by domain: weight {strength}, title {semantic}, popularity {bias}, decay {decay}, direction {direction}, smoothing {smooth}.'
    if trial==20:
        desc+=' Supplement with sampled history links for movies or high-confidence titles for Amazon.'
    return Mix(family,train,m,(p+.5).log()*bias,1,decay,.5,3),.006,desc
