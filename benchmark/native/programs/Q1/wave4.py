import torch
from torch import nn
import torch.nn.functional as F
from wave3 import Propagate

class Blend(Propagate):
    def __init__(self,family,train,args,hop,bridge,focus):
        super().__init__(family,train,args,hop)
        self.focus=focus
        self.bridge=bridge
        if bridge:
            self.map_title=nn.Linear(384,48,bias=False)
    def weights(self,x):
        w=super().weights(x)
        if not self.focus:
            return w
        v=self.semantic[x.clamp_min(0)]
        centroid=(w[:,:,None]*v).sum(1)
        # Prefer events coherent with the rest of the history.
        agreement=(centroid[:,None,:]*v).sum(-1)-w
        return F.normalize(w*(self.focus*agreement).exp(),p=1)
    def prior(self,x,w):
        out=super().prior(x,w)
        if self.bridge:
            t=self.map_title(self.semantic)
            user=(t[x.clamp_min(0)]*w[:,:,None]).sum(1)
            out=out+self.bridge*(user@t.T)
        return out

def build(domain,family,trial,train):
    i=trial-16
    hop,bridge,focus,lr=[(3,1,0,.006),(2,0,3,.005),(3,0,0,.004),(2,1,0,.005),(4,.6,2,.006)][i]
    if domain=='ml100k':
        args=(.9,8,2,.85,.85,.5,.25,1,.65)
        if i==2: args=(.85,8,3,.78,.95,.5,.55,.5,.6)
        if i>=3: args=(.8,7,2,.84,.88,.52,.2,.5,.6)
    elif domain=='instruments':
        args=(1,2,3,.95,1,.45,1,1,.65)
        if i==2: args=(1,1,5,.9,1,.35,1,1,.9)
        if i>=3: args=(1,1.5,2,.97,1,.35,1,1,.85)
    else:
        args=(1,7,2,.95,1,.4,.4,1,.65)
        if i==2: args=(1,8,3,.86,.95,.5,.7,.5,.6)
        if i>=3: args=(1,8,3,.95,1,.4,.25,1,.7)
    return Blend(family,train,args,hop,bridge,focus),lr,f'Combine shared neighbors with learned title metric weight {bridge} and semantic history focus {focus}. Graph decay {args[4]}, reverse {args[6]}'
