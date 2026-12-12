import torch
import torch.nn.functional as F
from starter import NextItem

def pair(train,k,decay=1.):
    n=len(train["pop"])
    x=train["x"][:,-k:]
    y=train["y"]
    weights=(decay**torch.arange(k-1,-1,-1).float()).expand_as(x)
    valid=x>=0
    return torch.zeros(n*n).scatter_add_(0,(x*n+y[:,None])[valid],weights[valid]).view(n,n)

def pool(x,table,k,decay=1.):
    x=x[:,-k:]
    weights=(decay**torch.arange(k-1,-1,-1).float())*(x>=0)
    return F.embedding_bag(x.clamp_min(0),table,mode='sum',per_sample_weights=weights)

class Mix(NextItem):
    def __init__(self,family,train,k,decay,sym,content,popularity,scale,neural):
        super().__init__(family,0,train)
        self.k,self.decay,self.content,self.neural=k,decay,content,neural
        c=pair(train,k,decay)
        p=train['pop'].float()+1
        c=(c+sym*c.T)/(p[:,None]*p[None,:]).sqrt()
        self.register_buffer('c',scale*c)
        self.register_buffer('prior',popularity*p.log())
        self.register_buffer('titles',train['text'])
    def forward(self,x):
        h=super().forward(x)
        if self.training:return h
        logits=h*self.neural+self.prior+2*pool(x,self.c,self.k,self.decay).log1p()
        if self.content:
            logits+=self.content*(F.normalize(pool(x,self.titles,self.k,self.decay))@self.titles.T)
        return logits

def build(domain,family,trial,train):
    ml=domain=='ml100k'
    opts={
      2:(5,1.,0.,0 if ml else 5.,0 if ml else .3,100,1.),
      3:(10,.72,.35,1 if ml else 6.,.15,100,.55),
      4:(5,1.,1.,2 if ml else 9.,.4,50,.45),
      5:(20,.9,.1,0 if ml else 4.,.5,40,.4)
    }
    return Mix(family,train,*opts[trial]),.01,'Normalized transition hybrid. Window, decay, reverse weight, title, popularity, count scale and neural weight '+str(opts[trial])
