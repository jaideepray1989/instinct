from wave3 import *

def build(domain,family,trial,train):
    i=trial-16
    p=train['pop'].float()+1
    movie=domain=='ml100k'
    music=domain=='music'
    bias=.95 if movie else (.35 if music else .85)
    prior=p.log()*bias
    mix=[.97,.42,.78,.65,.75][i]
    decay=[.68,.75,.76,.68,.66][i] if movie else ([.9,.96,.9,.93,.84][i] if music else [.75,.8,.78,.77,.72][i])
    c=graph(train,domain,([.85,.9,.96,.85,.86][i] if movie else 1.),mix,not movie)
    if i==2:
        target=torch.bincount(train['y'],minlength=len(p)).float()
        prior+=.6*((target+1)/p).log()
    if i==3:
        # Shrink popularity normalization for items with few observations.
        r=(p/(p+(25 if movie else 3))).sqrt()
        c=c*r[:,None]*r
    scale=80 if movie else 10
    s=(scale*c).log1p()*(3 if movie else 3.1)
    title=(1.4 if movie else 4.)
    if i==4:
        s=s*1.15
        title*=.35 if movie else .55
        prior*=.85
    mat=s+semantic(train)*title
    return Hybrid(family,train,prior,mat,decay,.25),.0017,['near-forward transitions','broader context, moderate direction','forward target propensity','regularize sparse pair norms','more pair weight, less text'][i]
