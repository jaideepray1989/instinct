from wave1 import pairs,Mix,pool
import torch
import torch.nn.functional as F

def same_prefix(t):
    x,y=t['x'],t['y']
    n=len(t['pop'])
    _,g,c=torch.unique(x,dim=0,return_inverse=True,return_counts=True)
    ids=g.argsort()
    sizes=c[g[ids]]
    a=torch.arange(len(x))
    m=torch.zeros(n,n)
    for offset in range(1,13):
        keep=(a+offset<len(x)) & (g[ids]==g[ids.roll(-offset)]) & (x[ids,-2]>=0)
        r=ids[keep]
        b=ids[(a+offset)[keep]]
        w=(sizes[keep].float()/5).clamp_min(1).reciprocal()
        m.index_put_((y[r],y[b]),w,accumulate=True)
    m.fill_diagonal_(0)
    return m+m.T

class Match(Mix):
    def kernel(self):
        t=self.text
        sim=t@t.T
        sim[(sim>.9999).sum(1)>5]=0
        self.register_buffer('sim',(sim-.25).relu().square())
        return self
    def forward(self,x):
        y=super().forward(x)
        if self.training or not hasattr(self,'sim'):return y
        x=x[:,-self.k:]
        return y+14*pool(x,self.sim,self.d).log1p()

def make(family,t,k,d,s,c,e,tie,ker,beta=.5,a=.4):
    m=pairs(t,k,d)
    m=m+s*m.T
    if tie:m+=tie*same_prefix(t)
    p=1+t['pop'].float()
    m=m/p[:,None].sqrt()/p.pow(beta)
    model=Match(family,t,m,k,d,a,2,c,e,100*6**(beta-.5))
    return model.kernel() if ker else model

def build(domain,family,trial,train):
    if domain=='ml100k':
        opts=[(6,.48,.15,2,.5,0,False),(10,.72,.4,2,.5,.5,False),
        (10,.72,.4,2,.5,2,False),(10,.72,.4,2,.5,5,False),(8,.68,.2,1,.4,0,True)]
    else:
        opts=[(12,.9,.5,2,.45,0,False,.3),(12,.9,.5,4,.45,.7,False,.3),
          (12,.9,.5,4,.45,3,False,.3),(12,.9,.5,2,.45,1,True,.3),
          (10,.85,.5,2,.45,0,True,.3)]
    opt=opts[trial-11]
    return make(family,train,*opt),.01,f'Window/decay/reverse/title/pop/tied prefix/squared cosine kernel/optional target exponent {opt}'
