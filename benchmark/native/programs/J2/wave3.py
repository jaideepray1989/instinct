from wave2 import *

def ties(t,n):
    _,ids,c=torch.unique(t['x'],dim=0,return_inverse=True,return_counts=True)
    perm=ids.argsort()
    y=t['y'][perm]
    size=c[ids[perm]]
    start=c.cumsum(0)[ids[perm]]-size
    left=torch.repeat_interleave(torch.arange(len(size)),size)
    right=start[left]+torch.arange(len(left))-(size.cumsum(0)-size)[left]
    return torch.bincount(y[left]*n+y[right],weights=size[left].float().rsqrt(),minlength=n*n).view(n,n)

def kernel(t,a,src,dst,co,txt,pop,blend,sm=1.):
    p=t['pop'].float()+sm
    q=torch.bincount(t['y'],minlength=len(p)).float()+sm
    k=co*torch.log1p(a/p[:,None]**src/p[None,:]**dst)
    if txt:
        v=F.normalize(t['text']-t['text'].mean(0))
        k.add_((v@v.T).clamp_min_(0).square_(),alpha=txt)
    k.fill_diagonal_(0)
    return k,pop*p.log()+blend*(q.log()-p.log())

def build(domain,family,trial,train):
    i=trial-11
    mov=domain=='ml100k'
    music=domain=='music'
    if mov:
        a=matrix(train,10,.92)
        a=a+a.T
        spec=[(.4,.4,7,1,.9,.4,.77),(.4,.4,7,1,.9,0,.77),(.3,.4,4,.5,1,0,.72),(.35,.45,7,1,.9,.3,.86),(.45,.4,8,0,.8,.6,.73)]
        if i==4:a+=matrix(train,3,.85)*2
    else:
        a=matrix(train,20,1.)
        rev=[.25,.25,.1,0,.4][i]
        a=(a+rev*a.T)*(2/(1+rev))
        spec=[(.5,.5,10,3,.65,1,.97),(.5,.5,10,3,.65,.4,.97),(.25,.5,6,3,.8,1,.98),(.5,.4,9,1,.85,1.65,1),(.45,.55,12,4,.75,.8,.9)]
    extra=[0,1,0,2,.45][i]
    if extra:a.add_(ties(train,len(train['pop'])),alpha=extra)
    *args,r=spec[i]
    k,b=kernel(train,a,*args)
    return Combo(train,family,k,b,r,.38 if mov else .22,.6),.003,f"Same-prefix affinity {extra}, log target/count adjustment {args[-1]}, source and destination normalization {args[:2]}"
