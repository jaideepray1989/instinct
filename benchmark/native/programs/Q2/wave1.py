from starter import NextItem
import torch
import torch.nn.functional as F

class Hybrid(NextItem):
    def __init__(self, family,t,power=.55,sem=0.,cf=1.,prior=.75,decay=.95,rev=.5,neural=.6):
        super().__init__(family,0,t)
        n=len(t['pop'])
        x,y=t['x'],t['y']
        i,j=torch.where(x>=0)
        a=x[i,j]
        pair=torch.zeros(n,n)
        pair.index_put_((a,y[i]),decay**(19-j),accumulate=True)
        pair=pair+rev*pair.T
        p=t['pop'].float()+1
        sim=pair/(p[:,None]*p[None,:])**power
        title=F.normalize(t['text']-t['text'].mean(0))
        self.register_buffer('s',sim*cf)
        self.register_buffer('title',(title@title.T).clamp_min(0)**3*sem if sem else None)
        self.register_buffer('base',p.log()*prior)
        self.decay=decay
        self.neural=neural
    def pool(self,x,table):
        w=(x>=0).float()*self.decay**torch.arange(19,-1,-1)
        return F.embedding_bag(x.clamp_min(0),table,per_sample_weights=w,mode='sum')
    def forward(self,x):
        out=super().forward(x)*self.neural
        affinity=self.pool(x,self.s)
        z=self.base+out+2*torch.log1p(affinity*8)
        if self.title is not None:
            z=z+self.pool(x,self.title)/(x.ge(0).sum(1,True)**.4)
        return z

def build(domain,family,trial,train):
    opts=[dict(cf=0,prior=1),dict(),dict(sem=6),dict(power=.35,sem=3,decay=.8,rev=.1)]
    kw=opts[trial-2]
    return Hybrid(family,train,**kw),.004,'Hybrid with smoothed popularity, lagged item affinity and centered title similarity '+str(kw)
