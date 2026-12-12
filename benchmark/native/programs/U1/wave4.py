import torch
import torch.nn.functional as F
from wave3 import Shift

class Fusion(Shift):
    def __init__(self,family,train,opts,trend,tie,extra,initial,center):
        super().__init__(family,train,opts,trend,tie,extra)
        if initial:
            # Short prefixes expose pairs of early items even if neither is a training target.
            x=train['x']
            x=x[(x[:,-2]>=0)&(x[:,-6]<0),-5:]
            x=torch.unique(x,dim=0)
            p=train['pop'].float()+1
            n=len(p)
            u,v=torch.triu_indices(5,5,1)
            a,b=x[:,u],x[:,v]
            mask=a>=0
            edges=(a*n+b)[mask]
            m=torch.zeros(n*n).scatter_add_(0,edges,torch.ones_like(edges,dtype=torch.float)).view(n,n)
            self.c+=initial*opts[5]*(m+m.T)/p[:,None].pow(opts[3])/p[None,:].pow(opts[4])
        if center:
            self.titles=F.normalize(self.titles-self.titles.mean(0))

def build(domain,family,trial,train):
    i=trial-16
    if domain=='ml100k':
        opts=(10,.73,.4,.5,.42,75,0,.5,.25,.35,10)
        changes=[(.4,1.6,.7,0,False),(.5,3.,.5,0,False),(.4,1.,1.,.4,False),(.4,1.,.7,0,True),(.3,2.,1.4,0,False)]
    elif domain=='instruments':
        opts=(20,.94,.25,.5,.45,30,1.5,2.5,.45,.4,0)
        changes=[(0,2.,0,0,False),(0,1.,0,.3,False),(0,1.,0,1.,False),(0,1.,0,0,True),(.25,1.5,0,.5,True)]
    else:
        opts=(20,.9,.08,.5,.5,40,0,4,.55,.45,10)
        changes=[(.3,1.5,.6,0,False),(.25,1.,.5,.3,False),(.25,1.,.5,1.,False),(.25,1.,.5,0,True),(.25,1.5,.6,.5,True)]
    return Fusion(family,train,opts,*changes[i]),.008 if domain=='instruments' else .003,'Augment co-target graph with early item co-occurrence and centered title cosine. Trend, ties, long, early, center '+str(changes[i])
