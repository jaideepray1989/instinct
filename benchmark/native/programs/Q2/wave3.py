from wave2 import Context
import torch
import torch.nn.functional as F

class Diffuse(Context):
    def __init__(self,family,t,hop=0.,trend=0.,**kw):
        super().__init__(family,t,**kw)
        if hop:
            rows=F.normalize(self.s)
            self.s.addmm_(rows,rows.T,alpha=hop)
        if trend:
            n=len(self.base)
            ends=torch.bincount(t['y'],minlength=n).float()
            starts=t['x'][:,-1]
            starts=torch.bincount(starts[starts>=0],minlength=n).float()
            self.base+=trend*((ends+3)/(starts+3)).log()
    def pool(self,x,table):
        i,j=torch.where(x>=0)
        offsets=x.ge(0).sum(1).cumsum(0)
        return F.embedding_bag(x[i,j],table,torch.cat((torch.zeros(1,dtype=torch.long),offsets[:-1])),per_sample_weights=self.decay**(19-j),mode='sum')

def build(domain,family,trial,train):
    if domain=='ml100k':
        kw=dict(power=.35,decay=.8,rev=.1,prior=.75)
        opts=[(.1,0),(.35,0),(0,1),(0,2),(.12,1.5)]
    elif domain=='music':
        kw=dict(power=.3,decay=.85,rev=.05,prior=.7,extra=.4,cf=2,sem=2)
        opts=[(.25,0),(1,0),(0,.7),(0,1.5),(.45,1)]
    else:
        kw=dict(power=.5,decay=.95,rev=.35,prior=.9,sem=3)
        opts=[(.07,0),(.25,0),(0,.75),(0,1.5),(.1,1)]
    hop,trend=opts[trial-11]
    return Diffuse(family,train,hop,trend,**kw),.004,f'Smooth with transition-profile cosine {hop}, tilt popularity toward targets vs final context frequency {trend}.'
