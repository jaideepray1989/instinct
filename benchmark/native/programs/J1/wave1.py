import torch
from torch import nn
import torch.nn.functional as F
from starter import NextItem

def counts(train, window=20, symmetric=1., together=1., discount=.5):
    x,y=train["x"][:,-window:],train["y"]
    n=len(train["pop"])
    valid=x>=0
    r,c=valid.nonzero(as_tuple=True)
    a=torch.zeros(n,n)
    a.index_put_((x[r,c],y[r]),valid.sum(1).float().pow(-discount)[r],accumulate=True)
    a=a+symmetric*a.T
    if together:
        # Repeated nonempty prefixes signal simultaneous baskets.
        _,g,k=torch.unique(x[valid.any(1)],dim=0,return_inverse=True,return_counts=True)
        z=y[valid.any(1)]
        p=k[g].clamp(max=128)
        i=torch.arange(len(z)).repeat_interleave(p)
        j=g.argsort()[(k.cumsum(0)-k)[g[i]]+torch.arange(len(i))-(p.cumsum(0)-p)[i]]
        a.index_put_((z[i],z[j]),together*p[i].float().pow(-discount),accumulate=True)
    a.fill_diagonal_(0)
    return a

class Blend(nn.Module):
    def __init__(self,family,train,alpha=.5,sim=0.,popular=.35,scale=1.,neural=.55,window=20,**kw):
        super().__init__()
        self.net=NextItem(family,0,train)
        self.net.window=20
        if family=="dnn": self.net.readout.weight=self.net.emb.weight
        self.pop=(train["pop"].float()+1).log()
        self.popular,self.neural,self.scale=popular,neural,scale
        self.window=window
        a=counts(train,**kw)
        w=(-alpha*self.pop).exp()
        self.a=a*w[:,None]*w
        self.sim=sim
        if sim:
            t=F.normalize(train["text"]-train["text"].mean(0))
            self.t=(t@t.T).clamp_min(0).square()
    def forward(self,x):
        pred=self.net(x)
        if self.training: return pred
        x=x[:,-self.window:]
        v=(x>=0).float()
        def aggregate(a):
            return F.embedding_bag(x.clamp_min(0),a,mode='sum',per_sample_weights=v)
        a=aggregate(self.a)
        score=(a*30).log1p()*self.scale
        if self.sim: score=score+self.sim*aggregate(self.t)/v.sum(1,True).clamp_min(1).sqrt()
        return score+self.neural*pred+self.popular*self.pop

def build(domain,family,trial,train):
    args=[
        dict(alpha=.5),dict(alpha=.32,sim=4,popular=.15),dict(alpha=.6,sim=8,popular=.6,neural=.25),
        dict(alpha=.45,window=5,sim=3,symmetric=.2,together=3.)
    ][trial-2]
    return Blend(family,train,**args),.01,"Long neural history plus training basket and transition affinities "+str(args)
