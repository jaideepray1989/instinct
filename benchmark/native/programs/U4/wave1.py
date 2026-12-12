from starter import NextItem
import torch
import torch.nn.functional as F

def links(train,k=5,decay=1.):
    x,y=train["x"][:,-k:],train["y"]
    n=len(train["pop"])
    mask=x>=0
    a=torch.zeros(n,n)
    w=decay**torch.arange(k-1,-1,-1).float()
    a.index_put_((x[mask],y[:,None].expand_as(x)[mask]),w.expand_as(x)[mask],accumulate=True)
    return a

class Mix(NextItem):
    def __init__(self,family,train,k=5,decay=1.,rev=0.,power=.5,title=5.,pop=.3,net=1.,scale=100.,recipe=0):
        super().__init__(family,recipe,train)
        p=train["pop"].float()+1
        self.prior=pop*p.log()
        a=links(train,k,decay)
        self.a=(a+rev*a.T)*scale/p[:,None].sqrt()/p.pow(power)
        self.w=decay**torch.arange(k-1,-1,-1).float()
        self.t=train["text"]
        self.tc,self.nc=title,net
    def forward(self,x):
        z=super().forward(x)
        if self.training:return z
        x=x[:,-len(self.w):]
        w=(x>=0)*self.w
        h=F.embedding_bag(x.clamp_min(0),self.a,mode="sum",per_sample_weights=w)
        q=F.embedding_bag(x.clamp_min(0),self.t,mode="sum",per_sample_weights=w)
        return self.nc*z+2*h.log1p()+self.tc*(F.normalize(q)@self.t.T)+self.prior

def build(domain,family,trial,train):
    cfg={
      2:({},'Balanced directed five-item pairs with title and popularity corrections'),
      3:(dict(k=3,title=0.,pop=0.),'Test recent balanced counts alone as neural correction'),
      4:(dict(k=12,decay=.85,rev=.65,net=.4,title=4.,pop=.65),'Include reverse links and longer discounted prefixes'),
      5:(dict(k=20,decay=.94,rev=1.,power=.3,title=2.,net=.25,pop=.35),'Use symmetric graph with weaker target normalization and longer memory')
    }
    args,desc=cfg[trial]
    return Mix(family,train,**args),.01,desc
