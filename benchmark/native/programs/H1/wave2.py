import torch
from torch import nn
import torch.nn.functional as F
from wave1 import Rank,pairs,pool

class Hybrid(Rank):
    def __init__(self,t,fam,p,s,g,d,edge,rev,trend,scale=3.,width=40):
        super().__init__(t,fam,p,s,0,d,width=width,scale=scale,drop=.3)
        self.graph=g
        a=pairs(t,edge)
        b=a+rev*a.T
        degree=(b.sum(1)+b.sum(0))*.5
        self.register_buffer('aff',b/(degree[:,None]+10).sqrt()/(degree+10).sqrt())
        cnt=t['pop'].float()
        nxt=pairs(t,.7).sum(1)
        self.register_buffer('trend',trend*((cnt+5)/(nxt*cnt.sum()/nxt.sum()+5)).log())
        self.register_buffer('codeid',torch.arange(self.n)//((self.n+31)//32))
    def extra(self,x,w):
        return self.trend+self.graph*pool(self.aff,x,w)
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
        if self.fam=='gr':
            # Predict first token from context, add its log prior to slot evidence.
            first=(self.coarse(h)*2).log_softmax(1)
            z=z+first.index_select(1,self.codeid)
        if not self.training:
            z=z+self.extra(x,w)
            if self.semantic:
                z=z+self.semantic*(F.normalize(pool(self.txt,x,w))@self.txt.T)
        z=F.pad(z,(1,0)).scatter_(1,x+1,-100.)[:,1:]
        if self.fam!='gr': return z
        slots=F.pad(z,(0,(-self.n)%32),value=-100.).view(len(x),32,-1)
        # Joint uses the marginal over each block and conditional slot distribution.
        first=slots.logsumexp(2).log_softmax(1)
        return (first.unsqueeze(-1)+slots.log_softmax(2)).flatten(1)[:,:self.n]

def build(domain,family,trial,train):
    m=domain=='ml100k'
    cfg=([( .65,0,75,.8,1.,1.,0.),(.75,0,45,.82,.83,.45,0.),(.7,0,25,.7,.55,0.,0.),(.7,0,40,.86,.9,.25,1.5),(.95,0,25,.93,.95,1.,3.)] if m else
         [(1.,0,22,.95,1.,1.,0.),(.85,2,26,.96,.85,.5,0.),(.95,3,15,.88,.6,.1,0.),(1.,2,18,.95,1.,.35,1.),(1.1,1,10,.98,1.,1.,2.)])[trial-6]
    return Hybrid(train,family,*cfg),.006,f'Compare forward and symmetric weighted transitions, recency and terminal-event bias. Prior, title, graph, decay, edge decay, reverse, trend={cfg}'
