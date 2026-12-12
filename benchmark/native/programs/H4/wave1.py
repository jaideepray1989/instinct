from starter import NextItem
import torch
import torch.nn.functional as F

class Mix(NextItem):
    def __init__(self,family,t,p=1,c=0,s=0,scale=1,decay=1):
        super().__init__(family,0,t)
        self.window=20
        self.scale=scale
        self.decay=decay
        n=len(t['pop'])
        pop=t['pop'].float()+1
        self.prior=p*pop.log()
        self.sim=None
        if c:
            x,y=t['x'],t['y']
            i,j=(x>=0).nonzero(as_tuple=True)
            a=torch.bincount(x[i,j]*n+y[i],minlength=n*n).reshape(n,n).float()
            a+=a.T.contiguous()
            self.sim=c*torch.log1p(a*pop.mean()/torch.sqrt(pop[:,None]*pop))
        if s:
            z=F.normalize(t['text']-t['text'].mean(0))
            b=s*(z@z.T).clamp_min_(0).square_()
            self.sim=b if self.sim is None else self.sim+b
    def forward(self,x):
        out=super().forward(x)*self.scale+self.prior
        if self.sim is not None:
            w=self.decay**torch.arange(x.size(1)-1,-1,-1).float()*(x>=0)
            out=out+F.embedding_bag(x.clamp_min(0),self.sim,mode='sum',per_sample_weights=w)/w.square().sum(1,keepdim=True).clamp_min(1).sqrt()
        return out

def build(domain,family,trial,train):
    p,c,s=[(1,0,0),(.8,2,0),(.8,0,8),(.75,2,7)][trial-2]
    return Mix(family,train,p,c,s),.004,f'Long context with log frequency {p}, normalized symmetric co-occurrence {c}, centered title similarity {s}'
