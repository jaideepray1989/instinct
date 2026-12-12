from wave1 import Hybrid,pool,torch,F

def cobasket(t):
    n=len(t['pop'])
    x=t['x']
    key=((x[:,-4:]+1)*(n+1)**torch.arange(4)).sum(1)
    keys,idx=key.sort()
    y=t['y'][idx]
    out=torch.zeros(n*n)
    for d in range(1,16):
        mask=(keys[d:]==keys[:-d])&(keys[d:]>=n+1)
        pair=(y[d:]*n+y[:-d])[mask]
        out.scatter_add_(0,pair,torch.ones_like(pair,dtype=torch.float))
    out=out.reshape(n,n)
    return out+out.T

class Basket(Hybrid):
    def __init__(self,f,t,ties=0,trend=0,sharp=0,center=False,**kw):
        super().__init__(f,t,**kw)
        p=self.lp.exp()
        if ties:
            self.a+=ties*cobasket(t)/p[:,None]**kw.get('src',.5)/p**kw.get('power',.5)
        y=torch.bincount(t['y'],minlength=len(p)).float()
        x=t['x'][:,-1]
        old=torch.bincount(x[x>=0],minlength=len(p)).float()
        self.adj=trend*((y+2)/(old+2)).log()
        self.sharp=sharp
        if center:
            self.text=F.normalize(self.text-self.text.mean(0))
        if sharp:
            self.sim=(sharp*(self.text@self.text.T-1)).exp()
    def forward(self,x):
        z=super().forward(x)
        if self.training:return z
        if self.sharp:
            z=z+pool(x,self.sim,self.k,self.d).clamp_min(1e-10).log()
        return z+self.adj

def config(domain,i):
    movie=domain=='ml100k'
    inst=domain=='instruments'
    opts=dict(k=10 if movie else 15,d=.86 if movie else .90,rev=.65 if movie else 1.,txt=1 if movie else 5,bias=.25,net=.45, power=.4 if inst else .5)
    more=[
        dict(ties=2),
        dict(trend=1.6,ties=1),
        dict(ties=1,center=True,txt=2 if movie else 8,power=.6),
        dict(ties=1,sharp=4 if movie else 10,txt=0,trend=.8),
        dict(ties=2,trend=1.,net=.35,src=.85,power=.7,bias=.65,scale=700,txt=1 if movie else 6)
    ][i]
    opts.update(more)
    return opts

def build(domain,family,trial,train):
    opts=config(domain,trial-6)
    return Basket(family,train,**opts),.01,'Combine simultaneous targets and decayed symmetric transitions '+str(opts)
