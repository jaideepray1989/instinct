import torch
import torch.nn.functional as F
from wave1 import pool,pair
from wave2 import Graph

class Shift(Graph):
    def __init__(self,family,train,opts,trend,tie,extra):
        super().__init__(family,train,*opts)
        x=train['x']
        y=train['y']
        p=train['pop'].float()+1
        n=len(p)
        if trend:
            history=torch.bincount(x[x>=0],minlength=n)
            targets=torch.bincount(y,minlength=n)
            ratio=(targets+2)/(history+2*history.sum()/len(y))
            self.prior+=trend*ratio.log()
        if tie:
            # Count target co-occurrences across matching multi-event prefixes.
            # Two independent integer checksums keep group construction cheap.
            z=x+1
            key=(z*torch.arange(1,21)).sum(1)*1000000007+z.square().sum(1)
            idx=key.argsort()
            flat=torch.zeros(n*n)
            for j in range(1,9):
                a,b=idx[:-j],idx[j:]
                ok=(key[a]==key[b])&(x[a,-2]>=0)&(x[a]==x[b]).all(1)
                i=y[a[ok]]*n+y[b[ok]]
                flat.scatter_add_(0,i,torch.ones_like(i,dtype=torch.float))
            mat=flat.view(n,n)
            self.c+=opts[5]*tie*(mat+mat.T)/p[:,None].pow(opts[3])/p[None,:].pow(opts[4])
        self.extra=extra
        if extra:
            m=pair(train,20,.96)
            self.register_buffer('long',40*(m+.3*m.T)/(p[:,None]*p[None,:]).sqrt())
    def side(self,x):
        h=super().side(x)
        if self.extra:
            h=h+self.extra*pool(x,self.long,20,.96).log1p()
        return h

def build(domain,family,trial,train):
    ml=domain=='ml100k'
    ins=domain=='instruments'
    if ml:
        opts=(10,.73,.4,.5,.42,75,0,.5,.25,.35,10)
    elif ins:
        opts=(20,.94,.25,.5,.45,30,1.5,2.5,.45,.4,0)
    else:
        opts=(20,.9,.08,.5,.5,40,0,4,.55,.45,10)
    mod=[(.7,0,0),(1.6,0,0),(0,1.,0),(0,0,1.),(.8,.6,.6)][trial-11]
    return Shift(family,train,opts,*mod),.008 if ins else .003,'Test recent-target frequency relative to prefix frequency, co-target edges and long-window residual '+str(mod)
