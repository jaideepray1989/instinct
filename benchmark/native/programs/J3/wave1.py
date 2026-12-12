import torch
from torch import nn
import torch.nn.functional as F
from starter import NextItem

def pairs(t, decay=1., sym=1.):
    x,y=t['x'],t['y']
    n=len(t['pop'])
    i,j=(x>=0).nonzero(as_tuple=True)
    c=torch.bincount(x[i,j]*n+y[i],decay**(19-j).float(),minlength=n*n).view(n,n)
    return c+sym*c.T

def graph(t,decay=1.,sym=1.,reg=3.,power=.5):
    c=pairs(t,decay,sym)
    p=(t['pop'].float()+reg)**power
    return c.div_(p[:,None]).div_(p)

class Model(nn.Module):
    def __init__(self,t,f,prior=None,pop=1.,scale=1.,decay=1.,neural=.35):
        super().__init__()
        self.model=NextItem(f,11 if f!='slm' else 3,t)
        self.register_buffer('prior',prior)
        self.register_buffer('bias',pop*(t['pop'].float()+.25).log())
        self.register_buffer('weight',decay**torch.arange(19,-1,-1).float())
        self.scale,self.neural=scale,neural
    def forward(self,x):
        logits=self.neural*self.model(x)+self.bias
        valid=x>=0
        if self.prior is not None:
            i,j=valid.nonzero(as_tuple=True)
            a=torch.sparse_coo_tensor(torch.stack((i,x[i,j])),self.weight[j],(len(x),len(self.bias)))
            g=torch.sparse.mm(a,self.prior)
            logits=logits+self.scale*g/g.amax(1,keepdim=True).clamp_min(1.e-6)
        return logits.scatter(1,x.masked_fill(~valid,0).where(valid,x[:,-1:]),-1.e4)

def build(domain,family,trial,train):
    if trial==2:
        return Model(train,family),.008,'Use log frequency offset, broad history, and remove seen items during fitting.'
    movie=domain=='ml100k'
    d,s,r,p,w,rec={3:(1,1,3,.6,4,1),4:(.8,.25,8,.8,5,.85),5:(1,1,12,.25,7,1)}[trial]
    return Model(train,family,graph(train,d,s,r),p,w,rec),.006,f'Fuse normalized item co-occurrences with shrinkage {r}, decay {d}, reverse {s}, max bonus {w}, log-pop weight {p}.'
