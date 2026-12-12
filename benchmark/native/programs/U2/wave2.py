from wave1 import Mix,pairs
import torch

def graph(t,k,d,s,alpha,beta,smooth=1.,hop=0):
    m=pairs(t,k,d)
    p=t['pop'].float()+smooth
    m=(m+s*m.T)/p[:,None].pow(alpha)/p.pow(beta)
    if hop:
        norm=m/m.sum(1,keepdim=True).clamp_min(1e-6)
        m=m+hop*torch.sparse.mm(norm.to_sparse(),m)
    return m

def build(domain,family,trial,train):
    movie=domain=='ml100k'
    if movie:
        k,d,s,alpha,beta,hop,c,e=[
          (8,.68,.2,.5,.5,0,3,.45),
          (15,.8,.25,.8,.4,0,3,.5),
          (20,.85,0,.65,.25,0,2,.2),
          (10,.8,.3,.5,.5,2,3,.4),
          (6,.9,1,.5,.7,0,3,.8)][trial-6]
    else:
        k,d,s,alpha,beta,hop,c,e=[
          (10,.85,.5,.5,.25,0,4,.4),
          (20,.92,1,.5,.5,1,4,.45),
          (12,.85,.6,.5,.5,3,6,.35),
          (10,.85,.5,.35,.65,0,4,.05),
          (15,.9,1,.5,.5,0,5,.85)][trial-6]
    m=graph(train,k,d,s,alpha,beta,hop=hop)
    scale=100* (100 if movie else 6)**(alpha+beta-1)
    model=Mix(family,train,m,k,d,.4,2,c,e,scale)
    return model,.01,f'Change recency to {k}/{d}, frequency powers {alpha}/{beta}, reverse {s}, second-hop diffusion {hop}, title {c}, pop {e}'
