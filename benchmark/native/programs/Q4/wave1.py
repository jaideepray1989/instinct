import torch
from torch import nn
import torch.nn.functional as F
from starter import NextItem

class Fusion(nn.Module):
    def __init__(self,domain,family,t,decay=.93,power=.55,sem=3.,cf=1.,pop=.65,scale=.45,sym=.8,table=None):
        super().__init__()
        self.core=NextItem(family,0,t)
        self.core.window=20
        self.core.drop=nn.Dropout(.2)
        if family=='dnn':
            self.core.tower.append(nn.LayerNorm(32))
        self.scale=scale
        n=len(t['pop'])
        p=(t['pop'].float()+1)
        if table is None:
            x,y=t['x'],t['y']
            i,j=(x>=0).nonzero(as_tuple=True)
            C=torch.bincount(x[i,j]*n+y[i],weights=decay**(19-j).float(),minlength=n*n).view(n,n)
            C=C+sym*C.T
            C.fill_diagonal_(0)
            C=C/((p[:,None]*p)**power)
            C=C/(C.sum(1).mean()/n+1e-6)
            z=t['text']
            z=F.normalize(z-z.mean(0))
            S=z@z.T
            table=cf*C+torch.expm1(sem*S.clamp_min(0))
        self.register_buffer('table',table)
        self.register_buffer('bias',pop*p.log())
        self.register_buffer('w',decay**torch.arange(19,-1,-1).float())
    def forward(self,x):
        w=self.w*(x>=0)
        w=w/w.sum(1,True).clamp_min(1)
        a=F.embedding_bag(x.clamp_min(0),self.table,mode='sum',per_sample_weights=w)
        logits=self.scale*self.core(x)+self.bias+a.log1p()
        return logits.scatter(1,x.where(x>=0,x[:,-1:]),-1e4)

def build(domain,family,trial,train):
    decay,power,sem,cf,pop,scale=[
        (.93,.55,6.,1.,.7,.45),
        (.85,.75,10.,.4,.5,.35),
        (.99,.6,0.,2.,.8,.55),
        (.8,.5,12.,0.,.7,.6)][trial-2]
    return Fusion(domain,family,train,decay,power,sem,cf,pop,scale),.005,f'Combine neural history with popularity {pop}, normalized transition strength {cf}, centered title kernel {sem}, decay {decay}'
