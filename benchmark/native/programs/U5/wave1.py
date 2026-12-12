import torch
from torch import nn
import torch.nn.functional as F
from starter import NextItem

def counts(t,k,decay=1.):
    n=len(t['pop'])
    x=t['x'][:,-k:]
    i=x*n+t['y'][:,None]
    w=(decay**torch.arange(k-1,-1,-1).float()).expand_as(x)
    return torch.bincount(i[x>=0],w[x>=0],minlength=n*n).reshape(n,n)

def pool(x,a,k,d=1.):
    x=x[:,-k:]
    w=(x>=0)*(d**torch.arange(k-1,-1,-1).float())
    return F.embedding_bag(x.clamp_min(0),a,mode='sum',per_sample_weights=w)

class Hybrid(nn.Module):
    def __init__(self,f,t,k=5,d=1.,rev=0.,power=.5,src=.5,txt=0.,bias=.3,net=.55,scale=100,weight=2.,recipe=0):
        super().__init__()
        self.base=NextItem(f,recipe,t)
        self.k,self.d,self.txt,self.bias,self.net,self.scale,self.weight=k,d,txt,bias,net,scale,weight
        p=t['pop'].float()+1
        self.lp=p.log()
        self.text=t['text']
        a=counts(t,k,d)
        self.a=(a+rev*a.T)/p[:,None]**src/p**power
    def forward(self,x):
        z=self.base(x)
        if self.training:return z
        y=self.net*z+self.bias*self.lp+self.weight*torch.log1p(self.scale*pool(x,self.a,self.k,self.d))
        if self.txt:
            y=y+self.txt*(F.normalize(pool(x,self.text,self.k,self.d))@self.text.T)
        return y

def build(domain,family,trial,train):
    m=domain=='ml100k'
    opts=[
        dict(txt=2 if m else 5),
        dict(k=10 if m else 5,d=.86,rev=.6,txt=1 if m else 5,bias=.25),
        dict(k=20,d=.92,rev=1.,txt=1 if m else 7,power=.35,bias=.1,net=.35),
        dict(k=3,rev=.25,power=.65,txt=0 if m else 8,bias=.5,net=.4,recipe=2)
    ][trial-2]
    return Hybrid(family,train,**opts),.01,'Balance directed co-occurrences with neural and title evidence '+str(opts)
