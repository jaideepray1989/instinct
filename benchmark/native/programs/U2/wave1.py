import torch
from torch import nn
import torch.nn.functional as F
from starter import NextItem

def pairs(train,window,decay=1.):
    n=len(train['pop'])
    x=train['x'][:,-window:]
    idx=x*n+train['y'][:,None]
    w=(decay**torch.arange(window-1,-1,-1).float()).expand_as(x)
    ok=x>=0
    return torch.bincount(idx[ok],weights=w[ok],minlength=n*n).view(n,n)

def pool(x,m,d):
    weights=(d**torch.arange(x.size(1)-1,-1,-1).float())*(x>=0)
    return F.embedding_bag(x.clamp_min(0),m,mode='sum',per_sample_weights=weights)

class Mix(nn.Module):
    def __init__(self,family,t,m,k,d,a,b,c,e,scale=100.):
        super().__init__()
        self.base=NextItem(family,0,t)
        self.register_buffer('m',m*scale)
        self.register_buffer('text',t['text'])
        self.register_buffer('pop',t['pop'].float().log1p())
        self.k,self.d,self.a,self.b,self.c,self.e=k,d,a,b,c,e
    def forward(self,x):
        y=self.base(x)
        if self.training: return y
        x=x[:,-self.k:]
        z=pool(x,self.m,self.d).log1p()
        title=F.normalize(pool(x,self.text,self.d))@self.text.T
        return self.a*y+self.b*z+self.c*title+self.e*self.pop

def build(domain,family,trial,train):
    k,d,s,c,e,a=[(5,1.,0,5,.3,1),(5,1.,0,0,0,1),(12,.85,.7,6,.4,.45),(20,.95,1,10,.55,.3)][trial-2]
    m=pairs(train,k,d)
    m=m+s*m.T
    p=(1+train['pop'].float()).sqrt()
    return Mix(family,train,m/p[:,None]/p,k,d,a,2,c,e),.01,f'Balanced item pairs, window {k}, reverse weight {s}, title {c}, pop {e}, learned weight {a}'
