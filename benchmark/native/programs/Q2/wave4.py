from wave3 import Diffuse
from starter import NextItem
import torch

class Fast(Diffuse):
    def forward(self,x):
        neural=NextItem.forward(self,x)
        scores=self.pool(x,self.s)
        scores.mul_(8).log1p_().mul_(2).add_(self.base)
        return scores.add_(neural,alpha=self.neural)

def build(domain,family,trial,train):
    if domain=='ml100k':
        power,decay,query,prior,trend=[(.35,.8,.8,.75,-.65),(.35,.8,.8,1,0),(.3,.85,.7,.8,-.4),(.3,.95,.85,.7,0),(.4,.85,.75,.95,-.25)][trial-16]
        kw=dict(power=power,decay=decay,query=query,prior=prior,trend=trend,rev=.08)
    elif domain=='instruments':
        hop,prior,rev,trend=[(.15,1,.35,0),(.25,1.15,.5,0),(.25,1,.1,-.4),(.5,1,.35,0),(.18,.85,.5,-.7)][trial-16]
        kw=dict(hop=hop,prior=prior,rev=rev,trend=trend,power=.5,decay=.95)
    else:
        extra,rev,prior,decay,trend=[(.4,.05,.7,.85,.6),(.25,0,.65,.95,.4),(.75,0,.85,.9,.5),(.5,.15,.85,.8,0),(.35,.025,.85,.95,0)][trial-16]
        kw=dict(extra=extra,rev=rev,prior=prior,decay=decay,trend=trend,power=.3,cf=2)
    m=Fast(family,train,neural=.55,**kw)
    m.drop=torch.nn.Dropout(.2)
    return m,.003,'Regularize learned history and remove separate title kernel. Domain-specific trend and co-occurrence '+str(kw)
