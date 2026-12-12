import torch
from torch import nn
import torch.nn.functional as F
from wave1 import Hybrid,graph

class Smooth(Hybrid):
    def __init__(self,*args,smooth=1.,**kwargs):
        super().__init__(*args,**kwargs)
        self.smooth=smooth
        if self.family=='gr':
            self.group=self.code//self.slots
    def history(self,x,w):
        g=F.embedding_bag(x,self.g,mode='sum',per_sample_weights=w)
        return self.smooth*torch.log1p(g*self.scale)
    def forward(self,x):
        valid=x>=0
        w=valid*self.decay**torch.arange(19,-1,-1).float()
        w=w/w.norm(dim=1,keepdim=True).clamp_min(.01)
        ids=x.clamp_min(0)
        pri=self.bias+self.history(ids,w)
        table=self.emb.weight
        if self.family=='slm':
            table=table+self.projection(self.text)
        h=self.drop(self.norm((table[ids]*w[:,:,None]).sum(1)))
        if self.family=='gr':
            # Group logit = coarse + logsumexp of its slot energies.
            # Conditional slot softmax cancels this partition in joint CE.
            out=pri+self.neural*(self.coarse(h).index_select(1,self.group)+self.fine(h).index_select(1,self.code))
        elif self.family=='slm':
            out=pri+self.neural*h@table.T
        else:
            out=pri+self.neural*self.readout(self.tower(h)+.5*h)
        return out.scatter(1,torch.where(valid,x,x[:,-1:]),-1e5)

def diffuse(g,k=48):
    v,i=g.topk(k,dim=1)
    return F.embedding_bag(i,g,mode='sum',per_sample_weights=F.normalize(v,p=1))

def title(train):
    t=train['text']
    t=F.normalize(t-t.mean(0))
    return (t@t.T).clamp_min_(0).square_()

def build(domain,family,trial,train):
    j=trial-6
    ml=domain=='ml100k'
    d=[.8,.6,.83,.85,.75][j]
    g=graph(train,decay=d,reverse=[.4,.1,.5,.35,.7][j],shrink=3 if ml else 1.,alpha=[.5,.5,.6,.55,.5][j])
    if j>=3:
        g+=diffuse(g)*[1.5,4][j-3]
    a=([.035,0,.015,.02,.05] if ml else [.12,.3,.08,.12,.2])[j]
    if a:g+=a*title(train)
    scale=([8,18,45,16,7] if ml else [40,30,90,35,25])[j]
    smooth=([3,2,3,3,2.5] if ml else [1.5,1.6,1.5,1.7,2])[j]
    p=[.8,.83,.95,.9,.75][j]
    model=Smooth(family,train,g,scale,p,d,neural=.24,drop=.4,smooth=smooth)
    return model,.004,f'Compress transitions with log(1+{scale}g)*{smooth}, decay {d}, title {a}, diffuse {j>=3}, damp learned residual'
