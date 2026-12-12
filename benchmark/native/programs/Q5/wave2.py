from wave1 import Model,bag,counts
import torch
import torch.nn.functional as F

class Fast(Model):
    def __init__(self,f,t,d=.95,sym=.7,power=.45,pop=.7,title=0.,gain=2.,scale=.8,smooth=10.,radius=10.,kernel=None,expo=4.):
        super().__init__(f,t,d,sym,power,pop,title,gain,scale,smooth,kernel)
        self.radius=radius
        if title:
            self.register_buffer('semantic', (self.text@self.text.T).relu_().pow_(expo))
    def pool(self,x,k):
        w=self.dec**torch.arange(19,-1,-1,dtype=torch.float)*(x>=0)
        return F.embedding_bag(x.clamp_min(0),k,mode='sum',per_sample_weights=w)
    def forward(self,x):
        b=bag(x,self.n,self.dec)
        base=self.prior+self.strength*torch.log1p(self.pool(x,self.K)*self.radius)
        if self.title:
            base=base+self.title*torch.log1p(self.pool(x,self.semantic)*5)
        return self.decode(b,base)

def build(domain,family,trial,train):
    if domain=='ml100k':
        args=[(.99,1,.35,.4,0,2),(.96,.5,.45,.55,.6,4),(.98,1,.55,.55,0,7),(.85,0,.4,.45,0,4),(.98,1,.5,.3,1,5)]
    else:
        args=[(.95,1,.45,.8,0,1),(.95,1,.45,.8,1,1),(.9,.3,.45,1,1.8,1.7),(.99,1,.3,.55,.5,1.8),(.99,1,.55,1.1,0,2)]
    a=args[trial-6]
    return Fast(family,train,*a),.003,f"Smooth graph and temper neural residual. Decay, reverse, target norm, prior, nonlinear title, graph = {a}"
