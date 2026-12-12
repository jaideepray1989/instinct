import torch
from torch import nn
import torch.nn.functional as F
from starter import NextItem

def matrix(t,w=10,decay=.92):
    x=t['x'][:,-w:]
    n=len(t['pop'])
    r,c=torch.where(x>=0)
    return torch.bincount(x[r,c]*n+t['y'][r],weights=decay**(w-1-c).float(),minlength=n*n).view(n,n)

def make(t,pop,beta,co,txt,rev=1.,w=10,decay=.92):
    a=matrix(t,w,decay)
    a=a+rev*a.T
    p=t['pop'].float()+1
    k=a/(p[:,None]*p[None,:]).pow(beta)
    v=F.normalize(t['text']-t['text'].mean(0))
    k=co*torch.log1p(k.clamp_min(0))+txt*(v@v.T).clamp_min(0).square()
    k.fill_diagonal_(0)
    return k,p.log()*pop

class Combo(nn.Module):
    def __init__(self,t,f,k,b,rec=.93,scale=.55,power=.6):
        super().__init__()
        self.base=NextItem(f,9 if f=='gr' else 3,t,width=24)
        self.register_buffer('k',k)
        self.register_buffer('b',b)
        self.rec,self.scale,self.power=rec,scale,power
    def prior(self,x):
        w=self.rec**torch.arange(19,-1,-1).float()*(x>=0)
        w=w/w.sum(1,True).clamp_min(1).pow(self.power)
        return F.embedding_bag(x.clamp_min(0),self.k,mode='sum',per_sample_weights=w)+self.b
    def forward(self,x):
        return self.scale*self.base(x)+self.prior(x)

def build(domain,family,trial,train):
    movie=domain=='ml100k'
    opt={2:(.95,.5,0,2),3:(.65,.5,10,3),4:(.9,.4,7,1),5:(.45,.65,22,4)}
    pop,beta,co,txt=opt[trial]
    k,b=make(train,pop,beta,co,txt)
    rec=[.98,.94,.77,.97][trial-2]
    return Combo(train,family,k,b,rec),.004,f"Log popularity {pop} plus symmetric cooccurrence power {beta} weight {co}, centered title similarity {txt}, recency {rec}"
