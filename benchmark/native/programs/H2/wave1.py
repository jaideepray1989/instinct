import torch
from torch import nn
import torch.nn.functional as F

def pairs(train,decay=1.):
    x,y=train['x'], train['y']
    n=len(train['pop'])
    m=torch.zeros(n,n)
    v=(x>=0)
    w=decay**torch.arange(19,-1,-1).float()
    m.index_put_((x[v],y[:,None].expand_as(x)[v]),w.expand_as(x)[v],accumulate=True)
    return m

def titles(train):
    a=train['text']
    a=F.normalize(a-a.mean(0))
    t=(a@a.T).clamp(0,1)
    t[(t>.9999).sum(1)>8]=0
    return t

class Hybrid(nn.Module):
    def __init__(self,family,train,mat,pop,rec=.95,strength=1.,width=32):
        super().__init__()
        n=len(pop)
        self.family=family
        self.register_buffer('m',mat)
        self.register_buffer('bias',pop)
        self.register_buffer('rec',rec**torch.arange(19,-1,-1).float())
        self.strength=strength
        self.e=nn.Parameter(torch.randn(n,width)*.07)
        if family=='slm':
            self.register_buffer('t',train['text'])
            self.proj=nn.Linear(384,width,bias=False)
        elif family=='gr':
            self.s=(n+31)//32
            self.register_buffer('o',train['order'])
            self.register_buffer('inv',self.o.argsort())
            self.coarse=nn.Linear(width,32)
            self.fine=nn.Linear(width,32*self.s)
        else:
            self.tower=nn.Sequential(nn.Linear(width,width),nn.GELU(),nn.Linear(width,n))
        self.norm=nn.LayerNorm(width)
    def forward(self,x):
        ids=x.clamp_min(0)
        w=self.rec*(x>=0)
        e=self.e
        if self.family=='slm':e=e+self.proj(self.t)
        h=self.norm((e[ids]*w[:,:,None]).sum(1))
        h=F.dropout(h,.35,self.training)
        prior=self.bias+F.embedding_bag(ids,self.m,mode='sum',per_sample_weights=w)/w.sum(1,True).clamp_min(1).sqrt()
        if self.family=='gr':
            z=F.pad(prior[:,self.o],(0,self.s*32-len(e)),value=-1e4).view(-1,32,self.s)
            first=(z.logsumexp(2)+self.strength*self.coarse(h)).log_softmax(1)
            second=(z+self.strength*self.fine(h).view_as(z)).log_softmax(2)
            return (first[:,:,None]+second).flatten(1)[:,self.inv]
        y=h@e.T if self.family=='slm' else self.tower(h)
        return prior+self.strength*y

def build(domain,family,trial,train):
    p=train['pop'].float()+1
    a,b,c,d=[
        (0,1.,1.,.9),(5,0,1,.97),(4,1.,.75,.93),(5,1.5,.2,1.)
    ][trial-2]
    m=pairs(train,.95)
    m=m+m.T
    m=(m*20/(p[:,None]*p).sqrt()).log1p()
    t=titles(train)
    return Hybrid(family,train,a*m+b*12*t.square(),c*p.log(),d,.6),.003,f"History graph {a}, squared title cosine {b}, log frequency {c}, decay {d}, neural residual"
