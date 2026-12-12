import torch
import torch.nn.functional as F
from wave1 import Mix,links

def pool(x,a,w):
    return F.embedding_bag(x.clamp_min(0),a,mode='sum',per_sample_weights=(x>=0)*w)

class Graph(Mix):
    def __init__(self,family,train,k=12,decay=.85,rev=.65,title=4.,pop=.65,net=.3,power=.5,src=.5,scale=100.,hop=0.,center=False,sharp=1.,context=0.,recipe=0):
        super().__init__(family,train,k,decay,rev,power,title,pop,net,scale,recipe)
        p=train['pop'].float()+1
        self.a*=p[:,None]**(.5-src)
        if context:
            x=train['x'][:,-k:]
            n=len(p)
            # links among prefix items recover training interactions without observed incoming links
            a=torch.zeros(n,n)
            for i in range(1,k):
                m=(x[:,-i-1]>=0)
                a.index_put_((x[m,-i-1],x[m,-i]),torch.ones_like(x[m,-i]).float(),accumulate=True)
            self.a+=context*scale*(a+a.T)/p[:,None]**src/p**power
        if sharp!=1:self.a.pow_(sharp)
        self.hop=hop
        if hop:
            b=self.a/self.a.sum(1,keepdim=True).clamp_min(.01)
            self.b=b.contiguous()
        if center:
            self.t=F.normalize(self.t-self.t.mean(0))
            # repeated placeholder titles
            _,idx,cnt=torch.unique(train['text'][:,:6],dim=0,return_inverse=True,return_counts=True)
            self.t[cnt[idx]>10]=0
    def forward(self,x):
        from starter import NextItem
        z=NextItem.forward(self,x)
        if self.training:return z
        x=x[:,-len(self.w):]
        h=pool(x,self.a,self.w)
        if self.hop:
            v,i=h.topk(24)
            h=h+self.hop*pool(i,self.b,v)
        q=pool(x,self.t,self.w)
        return self.nc*z+2*h.log1p()+self.tc*(F.normalize(q)@self.t.T)+self.prior

def build(domain,family,trial,train):
    cfg={
      6:(dict(center=True,title=7.,pop=.55),'Center title vectors and remove repeated placeholders to sharpen content match'),
      7:(dict(center=True,hop=3.,title=5.,pop=.4),'Propagate graph scores from top 24 neighbors'),
      8:(dict(center=True,context=.3,rev=1.,pop=.55),'Add adjacent prefix edges for missing initial transitions'),
      9:(dict(k=16,decay=.9,rev=1.,power=.75,src=.65,sharp=1.3,pop=.85,title=4.,center=True,scale=250.),'Emphasize distinctive neighbors and very strong links'),
      10:(dict(k=8,decay=.72,rev=.3,src=.25,power=.4,scale=40.,pop=.35,title=3.,center=True),'Favor highly recent directed associations')
    }
    args,desc=cfg[trial]
    return Graph(family,train,**args),.01,desc
