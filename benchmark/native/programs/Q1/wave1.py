import torch
from torch import nn
import torch.nn.functional as F
from starter import NextItem

def edges(train, decay=1.):
    x,y=train['x'],train['y']
    n=len(train['pop'])
    w=(x>=0)*decay**torch.arange(x.size(1)-1,-1,-1).float()
    return torch.zeros(n*n).scatter_add_(0,(x.clamp_min(0)*n+y[:,None]).flatten(),w.flatten()).view(n,n)

class Hybrid(NextItem):
    def __init__(self,family,train,prior=1.,graph=0.,title=0.,rec=.9,decay=.95,power=.5,scale=1.):
        super().__init__(family,0,train,48)
        self.rec,self.scale=rec,scale
        self.register_buffer('base',prior*train['pop'].float().clamp_min(1).log())
        self.register_buffer('semantic',F.normalize(train['text']-train['text'].mean(0)))
        self.title=title
        if graph:
            c=edges(train,decay)
            c=c+c.T
            p=(train['pop'].float()+2)**power
            sim=(c/p[:,None]/p[None,:]).fill_diagonal_(0)
            self.register_buffer('sim',graph*sim/sim.max(1).values.mean().clamp_min(1e-6))
        if family=='gr':
            self.perm=train['order']
            self.undo=self.perm.argsort()
    def weights(self,x):
        w=(x>=0)*self.rec**torch.arange(x.size(1)-1,-1,-1).float()
        return w/w.sum(1,keepdim=True).clamp_min(1)
    def prior(self,x,w):
        z=self.base
        if self.title:
            z=z+self.title*(F.embedding_bag(x.clamp_min(0),self.semantic,mode='sum',per_sample_weights=w)@self.semantic.T)
        if hasattr(self,'sim'):
            z=z+F.embedding_bag(x.clamp_min(0),self.sim,mode='sum',per_sample_weights=w)
        return z
    def forward(self,x):
        w=self.weights(x)
        table=self.emb.weight
        if self.family=='slm':
            table=table+self.projection(self.text)
        h=(table[x.clamp_min(0)]*w[:,:,None]).sum(1)
        z=self.prior(x,w)
        if self.family=='slm':
            out=z+self.scale*(h@table.T)
        elif self.family=='dnn':
            out=z+self.scale*self.readout(self.tower(h))
        else:
            n=len(table)
            mass=F.pad(z[...,self.perm],(0,self.groups*self.slots-n),value=-torch.inf).view(-1,self.groups,self.slots)
            first=(mass.logsumexp(-1)+self.scale*self.coarse(h)).log_softmax(1)
            second=(mass+self.scale*self.fine(h).view(-1,self.groups,self.slots)).log_softmax(-1)
            out=(first[:,:,None]+second).flatten(1)[:,self.undo]
        return out.scatter(1,x.clamp_min(0),torch.where(x>=0,-1e4,out.gather(1,x.clamp_min(0))))

def build(domain,family,trial,train):
    opts=[
    (dict(), 'Log frequency offset and recency pooling with history masking'),
    (dict(title=6), 'Centered title similarity plus popularity'),
    (dict(graph=8), 'Smoothed cosine cooccurrence graph plus popularity'),
    (dict(graph=6,title=5,prior=.75,rec=.8), 'Fuse semantic and item affinity with stronger recency')]
    kw,hyp=opts[trial-2]
    return Hybrid(family,train,**kw),.006,hyp
