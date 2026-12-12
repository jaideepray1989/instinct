import torch
from torch import nn
import torch.nn.functional as F
from starter import NextItem

def links(train, decay=1.):
    n=len(train['pop'])
    x,y=train['x'],train['y']
    i,j=(x>=0).nonzero(as_tuple=True)
    return torch.bincount(x[i,j]*n+y[i],weights=decay**(19-j).float(),minlength=n*n).view(n,n)

def semantic(train):
    t=train['text']
    t=F.normalize(t-t.mean(0))
    return (t@t.T).clamp_min_(0).square_()

class Model(nn.Module):
    def __init__(self,family,train,affinity,pop,scale=.35,decay=1.,recipe=1,power=.5):
        super().__init__()
        self.net=NextItem(family,recipe,train)
        self.register_buffer('matrix',affinity)
        self.register_buffer('prior',pop)
        self.scale,self.decay,self.power=scale,decay,power
    def forward(self,x):
        w=(self.decay**torch.arange(19,-1,-1).float())*(x>=0)
        s=F.embedding_bag(x.clamp_min(0),self.matrix,mode='sum',per_sample_weights=w)
        s=s/w.sum(1,True).clamp_min(1).pow(self.power)
        return self.prior+s+self.scale*self.net(x)

def build(domain,family,trial,train):
    p=(train['pop'].float()+1)
    a=links(train)
    if trial==2:
        return Model(family,train,a.zero_(),p.log(),.65),.005,'Full context with smoothed log popularity intercept'
    if trial==3:
        return Model(family,train,semantic(train)*8,p.log()*.8),.004,'Centered title cosine squared pooled over history plus popularity'
    a=a+a.T
    z=(a.sum(1)+6).rsqrt()
    a=a*z[:,None]*z[None,:]
    if trial==4:
        return Model(family,train,a*28,p.log()*.8),.004,'Symmetric degree-normalized history-target affinity'
    return Model(family,train,24*a+6*semantic(train),p.log()*.85,.3,.88),.004,'Recency-weighted semantic and collaborative affinity with popularity'
