from wave2 import *

class Evidence(PairNet):
    def __init__(self,f,t,c,power,smooth,prior,extra):
        super().__init__(f,t,*c)
        p=t['pop'].float()+1
        if extra:
            # Estimate undirected cooccurrence between recent history items.
            x=t['x'][:,-8:]
            n=len(p)
            a=torch.zeros(n*n)
            for d in range(1,8):
                src=x[:,:-d]
                ids=src*n+x[:,d:]
                ids=ids[src>=0]
                a.scatter_add_(0,ids,torch.full_like(ids,1/(8-d),dtype=torch.float))
            a=a.view(n,n)
            a=a+a.T
            a.fill_diagonal_(0)
            self.a.add_(a.div_(p[:,None].sqrt()).div_(p[None,:]**c[2]),alpha=extra)
        self.a.mul_((p/(p+smooth))[:,None].sqrt()).mul_((p/(p+smooth))[None,:]**c[2])
        # Rescale about one unit of log1p input
        self.a.mul_(self.scale).pow_(power)
        self.scale=1.
        self.lp=(p+prior).log()

def build(domain,family,trial,train):
    if domain=='ml100k':
        c=(20,10,.55,.75,0,.25,.25,.8,2,50)
        alt=(15,8,.5,.8,.5,.1,.22,.76,1.5,60)
        options=[(c,1.35,10,0,0),(c,.8,0,0,0),(c,1,3,0,.5),(alt,1.2,5,0,.3),(alt,1,0,0,0)]
    elif domain=='music':
        c=(12,10,.25,.4,2,0,.3,.9,1,15)
        alt=(20,14,.25,.5,1,.05,.25,.94,1,10)
        options=[(c,1.4,2,0,0),(c,.72,0,0,0),(c,1,0,0,1),(alt,1,1,0,2),(alt,.8,0,0,.5)]
    else:
        c=(10,8,.25,.5,1,.45,.5,.9,1,5)
        alt=(15,12,.4,.5,2,.7,.38,.93,1,9)
        options=[(c,1.4,3,0,0),(c,.65,0,0,0),(c,1,0,0,1),(alt,.8,1,2,.7),(alt,1,2,1,0)]
    cfg=options[trial-16]
    return Evidence(family,train,*cfg),.012,'Compare strong individual edges with repeated weak matches, shrink rare pairs and pool prefix cooccurrences '+str(cfg)
