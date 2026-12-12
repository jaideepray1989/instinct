import torch
import torch.nn.functional as F
from wave1 import Fusion

def graph(t,dec=.95,sym=1.,ties=0.,hop=0.,shrink=0.,power=.65):
    n=len(t['pop'])
    x,y=t['x'],t['y']
    i,j=(x>=0).nonzero(as_tuple=True)
    C=torch.bincount(x[i,j]*n+y[i],weights=dec**(19-j).float(),minlength=n*n).view(n,n)
    C=C+sym*C.T
    if ties:
        # Hash equal prefixes to collect within-event unordered pairs.
        key=(x*torch.arange(3,23).long()**9).sum(1)
        k,inv,num=key.unique(return_inverse=True,return_counts=True)
        idx=(num[inv]>1)&(x[:,-2]>=0)
        row=inv[idx]
        a=torch.sparse_coo_tensor(torch.stack([row,y[idx]]),torch.ones_like(row,dtype=torch.float),(len(k),n)).coalesce()
        C+=ties*torch.sparse.mm(a.T.coalesce(),a).to_dense()
    C.fill_diagonal_(0)
    if hop:
        d=C.sum(1).clamp_min(1)
        v,ix=C.topk(32,1)
        ii=torch.arange(n)[:,None].expand_as(ix)
        M=torch.sparse_coo_tensor(torch.stack([ii.flatten(),ix.flatten()]),(v/d[ix]).flatten(),(n,n))
        C+=hop*torch.sparse.mm(M,C)
    p=t['pop'].float()+shrink+1
    C.div_(p[:,None]**power).div_(p**power)
    return C/(C.mean()+1e-8)

def build(domain,family,trial,train):
    sym,ties,hop,shrink,power,pop,dec=[
        (1,1,0,0,.65,.73,.96),
        (.1,0,0,3,.65,.7,.93),
        (1,1,1,3,.7,.72,.96),
        (1,0,0,12,.85,.65,.98),
        (1,0,0,0,.4,.45,.94)][trial-6]
    C=graph(train,dec,sym,ties,hop,shrink,power)
    return Fusion(domain,family,train,dec,pop=pop,scale=.32,table=2*C),.004,f'Transition graph reverse {sym}, within-event {ties}, two-hop {hop}, popularity shrinkage {shrink} power {power} bias {pop}'
