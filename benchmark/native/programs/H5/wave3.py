from wave2 import Net,graph,torch,F,kernel,title

def ties(a,t):
    x=t['x']
    ok=(x[:,-2]>=0)
    y=t['y'][ok]
    _,g=torch.unique(x[ok],dim=0,return_inverse=True)
    ii=g.argsort()
    g=g[ii]
    y=y[ii]
    for k in range(1,min(32,len(g))):
        mask=g[k:]==g[:-k]
        if not mask.any():break
        r=y[k:][mask]
        c=y[:-k][mask]
        ones=torch.ones_like(r,dtype=torch.float32)
        a.index_put_((r,c),ones,accumulate=True)
        a.index_put_((c,r),ones,accumulate=True)
    return a

def prior(train,p,decay=.95,sym=1.,eta=.3,compress=1.,joint=False):
    a=graph(train,decay,sym)
    if joint: a=ties(a,train)
    if compress!=1: a.pow_(compress)
    return kernel(a,p,eta)

def build(domain,family,trial,train):
    p=train['pop'].float()
    ins=domain=='instruments'
    d,g,s,c,j=[
        (.42,.95,1.,1.,False),
        (.64,.72,1.,1.,False),
        (.68,.94,2.,1.,False),
        (.69,.95,1.,.5,False),
        (.69,.95,1.,1.,True)
    ][trial-11]
    h=prior(train,p,g,s,.3,c,j).mul_(9 if ins else 11)
    if ins:
        d=.88 if trial!=11 else .57
        h.add_(title(train),alpha=3)
    h.add_((p+.6).log(),alpha=.65 if ins else .6)
    return Net(family,train,h,d,.5),.004,f"Recent profile pooling {d}, graph decay {g}, reverse edges {s}, count power {c}, tied events {j}"
