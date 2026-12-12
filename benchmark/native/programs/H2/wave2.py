from wave1 import Hybrid,titles,pairs
import torch

def graph(train,decay,back,alpha,hop):
    p=train['pop'].float()+1
    m=pairs(train,decay)
    m=m+back*m.T
    if hop:
        paths=torch.sparse.mm(m.to_sparse(),m/m.sum(1,True).clamp_min(1))
        m=m+hop*paths
    return (m*2/(1+back)*(20/p[:,None])**.5*(20/p)**alpha).log1p()

def build(domain,family,trial,train):
    p=train['pop'].float()+1
    ml=domain=='ml100k'
    dec,back,alpha,hop,r=[
        (.95,1,.5,0,.95),(.88,.2,.5,0,.9),(.95,1,.25,0,.97),
        (.95,1,.5,1.5,.95),(.98,.35,.32,3.,1.)
    ][trial-6]
    m=graph(train,dec,back,alpha,hop)
    t=titles(train)
    scale=2 if ml else 1.7
    prior=m*scale+t.square()*(3 if ml else 4)
    return Hybrid(family,train,prior,p.log()*.75,r,.27),.002,f"Temper residual and graph. Pair decay {dec}, reverse {back}, popularity exponent {alpha}, 2-hop {hop}, history decay {r}"
