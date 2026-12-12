import torch
import torch.nn.functional as F
from starter import NextItem

def counts(t, decay=.9):
    x,y=t['x'],t['y']
    n=len(t['pop'])
    w=decay**torch.arange(19,-1,-1).float()
    flat=x*n+y[:,None]
    return torch.bincount(flat.flatten().clamp_min(0),((x>=0)*w).flatten(),minlength=n*n).view(n,n)

def semantic(t):
    z=t['text']
    z=F.normalize(z-z.mean(0))
    return z@z.T

def pool(x,mat,decay):
    w=(x>=0)*decay**torch.arange(x.size(1)-1,-1,-1).float()
    return F.embedding_bag(x.clamp_min(0),mat,mode='sum',per_sample_weights=w)/w.sum(1,keepdim=True).clamp_min(1)

class Hybrid(NextItem):
    def __init__(self,f,t,prior,mat=None,decay=.9,gain=.35):
        super().__init__(f, 0, t)
        self.register_buffer('prior',prior)
        self.register_buffer('mat',mat)
        self.decay,self.gain=decay,gain
    def forward(self,x):
        logits=self.gain*super().forward(x)+self.prior
        if self.mat is not None:
            logits=logits+pool(x,self.mat,self.decay)
        return logits

def build(domain,family,trial,train):
    p=train['pop'].float()+1
    movie=domain=='ml100k'
    mat=None
    if trial>=4:
        c=counts(train)
        c=c+c.T
        mat=(c* (80 if movie else 12)/((p[:,None]*p)**.5)).log1p()*(3 if movie else 2)
    if trial in (3,5):
        title=semantic(train)*(3 if movie else 7)
        mat=title if mat is None else mat+title*.65
    return Hybrid(family,train,p.log()*(1 if movie else .8),mat),.003,['popularity offset','centered title cosine + pop','symmetric recency counts + pop','combine collaborative and title evidence'][trial-2]
