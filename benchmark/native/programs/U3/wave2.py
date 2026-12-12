from wave1 import *
def cotargets(t):
    x=t['x']
    good=x[:,-2]>=0
    y=t['y'][good]
    n=len(t['pop'])
    # Sort by three terminal IDs to pool simultaneous targets on shared prefixes
    key=(x[good,-3:]+1)@torch.tensor([(n+1)**2,n+1,1])
    key,idx=key.sort()
    y=y[idx]
    a=torch.zeros(n*n)
    for d in range(1,18):
        q=key[:-d]==key[d:]
        ids=y[:-d][q]*n+y[d:][q]
        a.scatter_add_(0,ids,torch.ones_like(ids,dtype=torch.float))
    a=a.view(n,n)
    return a+a.T

class PairNet(nn.Module):
    def __init__(self,f,t,k,r,beta,back,sem,pop,net,decay,tie,scale):
        super().__init__()
        self.core=NextItem(f,0,t,16)
        self.r,self.sem,self.pop,self.net,self.decay,self.scale=r,sem,pop,net,decay,scale
        p=t['pop'].float()+1
        self.lp=p.log()
        c=counts(t,k,decay)
        a=c+back*c.T
        if tie:a.add_(cotargets(t),alpha=tie)
        self.a=a.div_(p[:,None].sqrt()).div_(p[None,:]**beta)
        self.title=t['text']
    def residual(self,x):
        x=x[:,-self.r:]
        w=(x>=0)*(self.decay**torch.arange(self.r-1,-1,-1).float())
        def pool(tab):
            return F.embedding_bag(x.clamp_min(0),tab,mode='sum',per_sample_weights=w)
        pair=pool(self.a).mul_(self.scale).log1p_().mul_(2)
        if self.sem:
            pair.addmm_(F.normalize(pool(self.title)),self.title.T,alpha=self.sem)
        return pair.add_(self.lp,alpha=self.pop)
    def forward(self,x):
        z=self.core(x)
        if self.training:return z
        return self.residual(x).add_(z,alpha=self.net)

def build(domain,family,trial,train):
    if domain=='ml100k':
        cfg=[(10,8,.5,.6,1,0,.4,.9,1,100),(5,6,.5,1,0,.15,.35,.92,1,100),(15,15,.5,1,0,.2,.3,.92,1,100),(10,8,.5,.5,1,0,.35,.9,0,40),(20,10,.55,.75,0,.25,.25,.8,2,50)]
    elif domain=='music':
        cfg=[(20,14,.4,.6,3,0,.35,.94,1,40),(12,10,.25,.4,2,0,.3,.9,1,15),(20,20,.5,1,2,.15,.2,1,1,25),(10,8,.3,.4,0,0,.4,.9,0,50),(20,14,.35,.65,4,0,.45,.8,2,60)]
    else:
        cfg=[(20,14,.35,.6,4,.3,.6,.94,1,10),(15,12,.35,.4,3,.4,.55,.9,1,3),(10,8,.5,.6,5,.2,.45,.9,0,18),(10,8,.25,.5,1,.45,.5,.9,1,5),(10,8,.4,.6,4,.65,.25,.9,1,6)]
    c=cfg[trial-6]
    return PairNet(family,train,*c),.012,'Test simultaneous targets, shrink sparse pair evidence, tune popularity prior '+str(c)
