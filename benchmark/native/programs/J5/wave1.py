import torch
import torch.nn.functional as F
from torch import nn
from starter import NextItem

def graph(train, decay=1., reverse=1., shrink=3., alpha=.5, power=1., **kwargs):
    n=len(train['pop'])
    x,y=train['x'],train['y']
    r,c=(x>=0).nonzero(as_tuple=True)
    a,b=x[r,c],y[r]
    m=torch.zeros(n*n)
    m.index_add_(0,a*n+b,decay**(19-c.float()))
    m=m.view(n,n)
    m=m+reverse*m.T
    p=train['pop'].float()+shrink
    return m.pow_(power).div_(p[:,None]**alpha).div_(p**alpha)

class Hybrid(NextItem):
    def __init__(self, family, train, g, scale=1., pop=.6, decay=.9, title=0., neural=.45, drop=.2, width=32, **kwargs):
        super().__init__(family,9 if family=='gr' else 1,train,width)
        self.g=g
        self.scale=scale
        self.decay=decay
        self.neural=neural
        self.drop=nn.Dropout(drop)
        self.bias=pop*(train['pop'].float()+.5).log()
        self.norm=nn.LayerNorm(width)
        if title:
            t=train['text']
            t=F.normalize(t-t.mean(0))
            self.g=self.g+title*(t@t.T).clamp_min_(0).square_()
    def forward(self,x):
        valid=x>=0
        w=valid*self.decay**torch.arange(19,-1,-1).float()
        w=w/w.norm(dim=1,keepdim=True).clamp_min(.01)
        ids=x.clamp_min(0)
        pri=self.bias+self.scale*F.embedding_bag(ids,self.g,mode='sum',per_sample_weights=w)
        table=self.emb.weight
        if self.family=='slm':
            table=table+self.projection(self.text)
        h=self.drop(self.norm((table[ids]*w[:,:,None]).sum(1)))
        if self.family=='gr':
            prior=pri.new_full((len(x),self.groups*self.slots),-torch.inf)
            prior[:,self.code]=pri
            prior=prior.view(-1,self.groups,self.slots)
            coarse=(prior.logsumexp(2)+self.neural*self.coarse(h)).log_softmax(1)
            fine=(prior+self.neural*self.fine(h).view_as(prior)).log_softmax(2)
            out=(coarse[:,:,None]+fine).flatten(1)[:,self.code]
        elif self.family=='slm':
            out=pri+self.neural*h@table.T
        else:
            out=pri+self.neural*self.readout(self.tower(h)+.5*h)
        return out.scatter(1,torch.where(valid,x,x[:,-1:]),-1e5)

def build(domain,family,trial,train):
    ml=domain=='ml100k'
    opts=[{},dict(decay=.95 if ml else .8,reverse=.25),dict(shrink=12.,alpha=.35),dict(decay=.9,reverse=.7)]
    g=graph(train,**opts[trial-2])
    scale=([8,12,2.5,9] if ml else [22,30,15,25])[trial-2]
    pop=[.75,.95,.55,.7][trial-2]
    title=([0,0,0,.32] if ml else [0,0,0,.24])[trial-2]
    return Hybrid(family,train,g,scale,pop,[.95,.75,.99,.9][trial-2],title),.006,'Neural residual on degree-normalized item transitions with popularity, recency weighting and seen masking. Graph '+str(opts[trial-2])+' title '+str(title)
