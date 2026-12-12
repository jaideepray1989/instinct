import torch
from wave2 import Recent
from wave1 import counts

class Local(Recent):
    def __init__(self,family,train,k=4,global_mix=.2,alpha=.42,symmetric=.25,together=2.,diffuse=1.,shrink=2.,**kw):
        # Keep complete prefixes for basket detection while emphasizing near neighbours.
        super().__init__(family,train,alpha=0,symmetric=symmetric,together=together,**kw)
        a=self.a*global_mix+counts(train,window=k,symmetric=symmetric,together=0.,discount=.25)
        w=(train['pop'].float()+shrink).pow(-alpha)
        a=a*w[:,None]*w
        if diffuse:
            p=a/a.sum(1,True).clamp_min(.01)
            val,idx=p.topk(12)
            extra=torch.zeros_like(a)
            for i in range(12):
                extra.addcmul_(a.index_select(0,idx[:,i]),val[:,i:i+1])
            a=a+diffuse*extra
        self.a=a

def build(domain,family,trial,train):
    ml=domain=='ml100k'
    args=[
        dict(k=1,global_mix=.35,decay=.45,diffuse=1.),
        dict(k=4,global_mix=.2,decay=.28,diffuse=2.),
        dict(k=9,global_mix=.8,decay=.2,diffuse=4.,shrink=6.),
        dict(k=3,global_mix=.4,decay=.15,diffuse=1.,symmetric=.9,together=6.,alpha=.55),
        dict(k=6,global_mix=.6,decay=.32,diffuse=3.,symmetric=.04,together=.2,alpha=.55)
    ][trial-11]
    args.setdefault('alpha',.5 if ml else .38)
    model=Local(family,train,sim=.3 if ml else 2.7,popular=.08,neural=.27,**args)
    return model,.011,"Weight local training transitions in addition to full baskets and diffuse over 12 neighbours "+str(args)
