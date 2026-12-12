import torch
import torch.nn.functional as F
from wave2 import Smooth,diffuse,title
from wave1 import graph

def semantic(train):
    t=train['text']
    _,i,c=torch.unique(t,dim=0,return_inverse=True,return_counts=True)
    ok=c[i]<12
    z=F.normalize(t-t[ok].mean(0))*ok[:,None]
    return (z@z.T).clamp_min_(0).square_()

class Mix(Smooth):
    def __init__(self,*args,aux=None,linear=0.,**kwargs):
        super().__init__(*args,**kwargs)
        self.aux=aux
        self.linear=linear
    def history(self,x,w):
        g=F.embedding_bag(x,self.g,mode='sum',per_sample_weights=w)*self.scale
        out=self.smooth*g.log1p()+self.linear*g
        if self.aux is not None:
            out+=F.embedding_bag(x,self.aux,mode='sum',per_sample_weights=w)
        return out

def build(domain,family,trial,train):
    j=trial-11
    ml=domain=='ml100k'
    inst=domain=='instruments'
    if ml:
        a=[.65,.7,.6,.65,.7][j]
        d=[.88,.9,.85,.96,.92][j]
        g=graph(train,decay=d,reverse=[.45,.5,.25,.8,1][j],alpha=a)
        scale=[70,120,32,60,130][j]
        smooth=[3,3.5,2.8,3.8,3.5][j]
        p=[1,1.05,.83,.92,1.1][j]
        aux=None if j<2 else semantic(train)*[.8,.4,1.5][j-2]
        linear=0.
    else:
        a=[.5,.55,.5,.6,.45][j]
        d=[.88,.93,.8,.95,.86][j]
        g=graph(train,decay=d,reverse=[.6,.85,.3,.8,.45][j],alpha=a,shrink=3.)
        if inst or j>=3:
            g+=diffuse(g)*([2,4,1,6,2] if inst else [0,0,0,3,1])[j]
        scale=([30,42,20,80,24] if inst else [18,24,14,35,10])[j]
        smooth=([1.8,2,1.5,2,1.6] if inst else [1,1.3,1.4,1.6,1.5])[j]
        p=[.78,.8,.65,.88,.58][j]
        aux=semantic(train)*([2,4,6,0,3] if inst else [6,9,4,5,6])[j]
        linear=0. if inst else [.65,.5,.8,.25,1.][j]
    model=Mix(family,train,g,scale,p,d,neural=.22,drop=.35,smooth=smooth,aux=aux,linear=linear)
    return model,.005,f'Separate cleaned title evidence from graph. Normalize graph exponent {a}, decay {d}, scale {scale}, log coefficient {smooth}, linear {linear}.'
