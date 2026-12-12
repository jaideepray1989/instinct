import torch
from wave1 import links,semantic,Model

def cotarget(train):
    # Assign a short key then verify exact prefix equality for all proposed pairs.
    x,y=train['x'],train['y']
    n=len(train['pop'])
    key=((x[:,-4:]+1)*(n+1)**torch.arange(4)).sum(1)
    key,perm=key.sort()
    sizes=key.unique_consecutive(return_counts=True)[1]
    starts=sizes.cumsum(0)-sizes
    # avoid large ambiguous groups anchored on only one popular item
    count=torch.where(sizes<=96,sizes,0)
    idx=torch.arange(len(y)).repeat_interleave(count.repeat_interleave(sizes))
    j=(torch.arange(len(idx))-(sizes*count).cumsum(0).sub(sizes*count).repeat_interleave(sizes*count))
    j=starts.repeat_interleave(sizes*count)+j%count.repeat_interleave(sizes*count)
    i,j=perm[idx],perm[j]
    ok=(x[i]==x[j]).all(1)&(x[i,-2]>=0)&(y[i]!=y[j])
    return torch.bincount(y[i[ok]]*n+y[j[ok]],minlength=n*n).float().view(n,n)

def build(domain,family,trial,train):
    movie=domain=='ml100k'
    inst=domain=='instruments'
    d,w,b,k,s,prior,title=((.81,.78,.23,1.95,.3,1.,1.) if movie else
       (.91,.91,.7,1.95,.35,1.,.8) if inst else (.81,.79,.32,2.6,.24,.84,3.))
    extra,sharp,boost,adj=[
        (0,1,1.,1.),(.25,1,1.,1.),(.8,1,1.,1.),(.35,2,1.6,1.),(0,2,2.,.78)
    ][trial-16]
    a=links(train,d)
    a=a+b*a.T
    if extra: a.add_(cotarget(train),alpha=extra)
    smooth=40 if movie else 10
    r=a.sum(1)+smooth
    c=a.sum(0)+smooth
    a.div_(r[:,None]*(c/c.sum())[None,:]+s).log1p_().mul_(k)
    a.add_(semantic(train).pow_(sharp),alpha=title*boost)
    p=(train['pop'].float()+1).log()
    return Model(family,train,a,p*prior*adj,.24,w,1,.65 if movie else .5),.003,f'Domain-adjusted directional lift plus co-target weight {extra}, cosine exponent {2*sharp}, semantic boost {boost}, popularity factor {adj}'
