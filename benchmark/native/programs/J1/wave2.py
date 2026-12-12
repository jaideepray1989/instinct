import torch
from wave1 import Blend

class Recent(Blend):
    def __init__(self,family,train,decay=.45,diffuse=0.,**kw):
        super().__init__(family,train,**kw)
        self.decay=decay
        if diffuse:
            a=self.a
            p=a/a.sum(1,True).clamp_min(.01)
            # Share evidence with nearest neighbours only.
            val,idx=p.topk(20)
            extra=torch.zeros_like(a)
            for i in range(20):
                extra.addcmul_(a.index_select(0,idx[:,i]),val[:,i:i+1])
            self.a=a+diffuse*extra
    def forward(self,x):
        if self.training: return self.net(x)
        pred=self.net(x)
        age=torch.arange(x.size(1)-1,-1,-1)
        weights=(x>=0)*torch.exp(-self.decay*age)
        def aggregate(a):
            return torch.nn.functional.embedding_bag(x.clamp_min(0),a,mode='sum',per_sample_weights=weights)
        score=(30*aggregate(self.a)).log1p()*self.scale
        if self.sim: score=score+self.sim*aggregate(self.t)/weights.sum(1,True).clamp_min(1).sqrt()
        return score+self.neural*pred+self.popular*self.pop

def build(domain,family,trial,train):
    ml=domain=='ml100k'
    args=[
        dict(decay=.55,symmetric=0.,together=0.,discount=0.),
        dict(decay=.35,symmetric=.05,together=.35,discount=.25,alpha=.6),
        dict(decay=1.,symmetric=.2,together=3.,discount=.5,window=5),
        dict(decay=.23,symmetric=.25,together=2.,diffuse=2.),
        dict(decay=.1,symmetric=.8,together=5.,discount=0.,diffuse=.5,alpha=.42)
    ][trial-6]
    args.setdefault('alpha',.46 if ml else .35)
    model=Recent(family,train,sim=.6 if ml else 3.5,popular=.13,neural=.32,**args)
    return model,.012,"Decay interactions by item age and compare directed vs simultaneous or diffused affinity "+str(args)
