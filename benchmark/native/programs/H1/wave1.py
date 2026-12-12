import torch
from torch import nn
import torch.nn.functional as F
from starter import NextItem

def pairs(t,decay=1.):
    x,y=t['x'],t['y']
    n=t['pop'].numel()
    i,j=(x>=0).nonzero(as_tuple=True)
    a,b=x[i,j], y[i]
    g=torch.zeros(n,n)
    g.index_put_((a,b),decay**(19-j).float(),accumulate=True)
    return g

def pool(table,x,w):
    return F.embedding_bag(x.clamp_min(0),table,per_sample_weights=w,mode='sum')

class Rank(nn.Module):
    def __init__(self,t,fam,prior=1.,semantic=0.,graph=0.,decay=.95,width=48,scale=4.,drop=.2):
        super().__init__()
        n=t['pop'].numel()
        self.n=n
        self.fam=fam
        self.emb=nn.Parameter(torch.randn(n,width)*.07)
        self.bias=nn.Parameter(torch.zeros(n))
        self.register_buffer('base',prior*(t['pop'].float()+1).log())
        self.register_buffer('weights',decay**torch.arange(19,-1,-1).float())
        self.drop=nn.Dropout(drop)
        self.scale=scale
        self.semantic=semantic
        self.register_buffer('txt',F.normalize(t['text']-t['text'].mean(0)))
        if fam=='slm':
            self.proj=nn.Linear(384,width,bias=False)
        if fam=='dnn':
            self.tower=nn.Sequential(nn.Linear(width,width),nn.GELU(),nn.Linear(width,width))
        if fam=='gr':
            self.coarse=nn.Linear(width,32)
            self.register_buffer('order',t['order'])
            self.register_buffer('inv',t['order'].argsort())
        self.graph=graph
        if graph:
            g=pairs(t)
            g=g+g.T
            d=(g.sum(1)+8).sqrt()
            self.register_buffer('aff',g/d[:,None]/d[None,:])
    def extra(self,x,w):
        return self.graph*pool(self.aff,x,w) if self.graph else 0.
    def forward(self,x):
        w=(x>=0).float()*self.weights
        w=w/w.norm(dim=1,keepdim=True).clamp_min(.001)
        table=self.emb
        if self.fam=='slm':
            table=table+self.proj(self.txt)
        h=pool(table,x,w)
        if self.fam=='dnn':
            h=h+self.tower(h)
        h=F.normalize(self.drop(h))
        z=self.base+self.bias+self.scale*(h@F.normalize(table).T)
        if self.semantic:
            z=z+self.semantic*(F.normalize(pool(self.txt,x,w))@self.txt.T)
        if not self.training:
            z=z+self.extra(x,w)
        z=F.pad(z,(1,0)).scatter_(1,x+1,-100.)[:,1:]
        if self.fam!='gr': return z
        slots=F.pad(z[:,self.order],(0,(-self.n)%32),value=-100.).view(len(x),32,-1)
        first=(slots.logsumexp(2)+self.coarse(h)*2).log_softmax(1)
        return (first.unsqueeze(-1)+slots.log_softmax(2)).flatten(1)[:,self.inv]

def build(domain,family,trial,train):
    m=domain=='ml100k'
    p,s,g,d=[(1,0,0,.95),(1,2 if m else 5,0,.95),(.8,1 if m else 4,30 if m else 14,.96),(.65,0 if m else 7,48 if m else 8,.82)][trial-2]
    return Rank(train,family,p,s,g,d),.006,f'Tied cosine residual with seen masking, log popularity {p}, centered title cosine {s}, symmetric cooccurrence {g}, decay {d}'
