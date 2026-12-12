import torch
import torch.nn.functional as F
from starter import NextItem
from wave1 import pair,pool

class Graph(NextItem):
    def __init__(self,family,train,k,d,r,a,b,s,hop,title,pop,net,recipe=0):
        super().__init__(family,recipe,train)
        self.k,self.d,self.title,self.net,self.hop=k,d,title,net,hop
        p=train['pop'].float()+1
        c=pair(train,k,d)
        c=c+r*c.T
        if hop:
            w=c+c.T
            self.register_buffer('walk',F.normalize(w,p=1,dim=1))
        self.register_buffer('c',s*c/p[:,None].pow(a)/p[None,:].pow(b))
        self.register_buffer('prior',pop*p.log())
        self.register_buffer('titles',train['text'])
    def side(self,x):
        g=pool(x,self.c,self.k,self.d)
        if self.hop:
            g=g+self.hop*(g@self.walk)
        return g.log1p()*2+self.prior+self.title*(F.normalize(pool(x,self.titles,self.k,self.d))@self.titles.T)
    def forward(self,x):
        h=super().forward(x)
        if self.training:return h
        return h*self.net+self.side(x)

def build(domain,family,trial,train):
    if domain=='ml100k':
        opts=[
        (8,.57,.15,.5,.5,100,0,0,.25,.35),
        (10,.68,.65,.5,.3,50,0,1,.15,.35),
        (10,.72,.35,.5,.5,100,1.,1,.2,.35),
        (10,.7,.3,.7,.65,500,0,0,.65,.3),
        (10,.74,.2,.5,.5,100,0,0,.4,.3,10)]
    else:
        ins=domain=='instruments'
        opts=[
        (20,.94,0,.5,.5,25,0,2,.7,.35),
        (20,.95,.4,.5,.25,12,0,3,.45,.35),
        (20,.9,.2,.5,.5,30,1.,3,.45,.35),
        (20,.86,.1,.5,.5,50,3.,2,.45,.4),
        (20,.88,.1,.5,.5,10 if ins else 35,0,4,.55,.55,10)]
    args=opts[trial-6]
    return Graph(family,train,*args),.003 if trial==10 else .01,'Compare directed recency, popularity exponents and two-hop graph smoothing with title and neural logits '+str(args)
