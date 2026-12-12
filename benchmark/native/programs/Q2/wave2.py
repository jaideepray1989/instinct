from wave1 import Hybrid
import torch

class Context(Hybrid):
    def __init__(self,family,t,extra=0.,query=None,**kwargs):
        super().__init__(family,t,**kwargs)
        if query is not None:
            self.decay=query
        if extra:
            x=t['x']
            i,j,k=torch.where((x>=0)[:,:,None] & (x>=0)[:,None,:])
            a,b=x[i,j],x[i,k]
            prefix=torch.zeros_like(self.s)
            prefix.index_put_((a,b),1./x.ge(0).sum(1)[i],accumulate=True)
            prefix.fill_diagonal_(0)
            p=t['pop'].float()+1
            self.s+=extra*prefix/(p[:,None]*p[None,:])**kwargs['power']

def build(domain,family,trial,train):
    if domain=='ml100k':
        options=[(.35,.8,.8,.1,.75,1),(.25,.6,.6,.1,.5,1),(.35,.45,.8,0,.6,2),(.45,.75,.55,.5,.85,4),(.25,.9,.65,0,.6,3)]
        power,decay,query,rev,prior,cf=options[trial-6]
        kw=dict(power=power,decay=decay,query=query,rev=rev,prior=prior,cf=cf)
    else:
        options=[(.35,.8,.1,.75,0,0),(.35,.8,.1,.75,1,3),(.25,.95,.5,.6,2,3),(.45,.95,.25,.8,1,6),(.3,.85,.05,.7,.4,1)]
        power,decay,rev,prior,extra,sem=options[trial-6]
        kw=dict(power=power,decay=decay,rev=rev,prior=prior,extra=extra,sem=sem,cf=2 if trial==10 else 1)
    return Context(family,train,neural=.7,**kw),.003,'Shorter directional movie transitions or add shared prefix co-occurrences for sparse Amazon: '+str(kw)
