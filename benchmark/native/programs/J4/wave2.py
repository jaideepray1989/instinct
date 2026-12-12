import torch
import torch.nn.functional as F
from wave1 import counts,Mix

def tie(t):
    x,y=t['x'],t['y']
    n=len(t['pop'])
    _,g,c=torch.unique(x,dim=0,return_inverse=True,return_counts=True)
    keep=(c[g]>1)&(c[g]<100)
    g,idx=g[keep].sort()
    yy=y[keep][idx]
    a=torch.zeros(n,n)
    if len(g):
        k=c[g]
        i=torch.arange(len(g)).repeat_interleave(k)
        first=torch.arange(len(g))
        first=torch.where(torch.cat([torch.ones(1,dtype=torch.bool),g[1:]!=g[:-1]]),first,0).cummax(0).values
        j=torch.arange(len(i))-(k.cumsum(0)-k)[i]+first[i]
        a.index_put_((yy[i],yy[j]),torch.ones_like(i,dtype=torch.float),accumulate=True)
    return a.fill_diagonal_(0)

def title(t):
    v=t['text']
    v=F.normalize(v-v.mean(0))
    return (v@v.T-.2).relu()

def build(domain,family,trial,train):
    p=train['pop'].float()
    a=counts(train)
    q=(p+2).sqrt()
    m=(a+a.T)/q[:,None]/q
    b=title(train)
    pop=(p+.5).log()
    if trial==6:
        return Mix(family,train,m*9+9*b,pop*.85,1,.93,.35),.005,'Double centered title weight with a modest collaborative component and lower neural learning rate.'
    if trial==7:
        return Mix(family,train,m*12+5*b,pop*.8,1,.59,.35),.006,'Give the last few events most of the weight in a title and collaborative kernel.'
    if trial==8:
        d=counts(train,.85)
        return Mix(family,train,26*d/q[:,None]/q+6*b,pop*.8,1,.82,.4),.006,'Use a directed recent transition matrix with title support.'
    if trial==9:
        c=tie(train)
        return Mix(family,train,m*10+10*c/q[:,None]/q+5*b,pop*.75,1,.91,.4),.006,'Include collaborative links between distinct items with matching training prefixes.'
    v=F.normalize((a+a.T)/q)
    return Mix(family,train,m*11+5*(v@v.T)+6*b,pop*.65,1,.95,.4),.005,'Combine two-hop neighborhood matching with stronger semantic and direct links.'
