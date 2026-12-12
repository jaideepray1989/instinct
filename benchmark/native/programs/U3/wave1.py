import torch
from torch import nn
import torch.nn.functional as F
from starter import NextItem

def counts(t,k,decay=1.):
    x=t['x'][:,-k:]
    n=len(t['pop'])
    w=decay**torch.arange(k-1,-1,-1).float()
    a=torch.zeros(n*n)
    a.scatter_add_(0,(x.clamp_min(0)*n+t['y'][:,None]).flatten(),((x>=0)*w).flatten())
    return a.view(n,n)

class Mix(nn.Module):
    def __init__(self,f,t,k,r,beta,back,sem,pop,net,decay=1.):
        super().__init__()
        self.core=NextItem(f,0,t)
        self.k,self.r,self.sem,self.pop,self.net,self.decay=k,r,sem,pop,net,decay
        p=t['pop'].float()+1
        self.lp=p.log()
        c=counts(t,k,decay)
        self.a=(c+back*c.T)/p[:,None].sqrt()/p[None,:]**beta
        self.title=t['text']
    def forward(self,x):
        z=self.core(x)
        if self.training:return z
        x=x[:,-self.r:]
        w=(x>=0)*(self.decay**torch.arange(self.r-1,-1,-1).float())
        h=torch.zeros(len(x),len(self.lp)).scatter_add_(1,x.clamp_min(0),w)
        return self.net*z+2*torch.log1p(100*(h@self.a))+self.sem*(F.normalize(h@self.title)@self.title.T)+self.pop*self.lp

def build(domain,family,trial,train):
    ml=domain=='ml100k'
    cfg={
        2:(5,5,.5,0,0 if ml else 5,0 if ml else .3,1),
        3:(10,8,.5,.6,2 if ml else 4,0,.55,.9),
        4:(20,14,.25,.2,1 if ml else 3,0,.4,.94),
        5:(5,5,.7,1,3 if ml else 6,-.15,.45)
    }[trial]
    return Mix(family,train,*cfg),.01,'Combine short neural history with normalized pair counts and title evidence '+str(cfg)
