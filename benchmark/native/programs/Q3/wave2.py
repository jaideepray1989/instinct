from wave1 import *

def context(t):
    x=t['x']
    n=len(t['pop'])
    # Pair the latest item in each distinct short prefix with all earlier ones.
    z=torch.unique(x[(x[:,0]<0)&(x[:,-2]>=0)],dim=0)
    a=z[:,:-1]
    idx=a*n+z[:,-1:]
    return torch.bincount(idx[idx>=0],minlength=n*n).view(n,n).float()

def build(domain,family,trial,train):
    movie=domain=='ml100k'
    p=train['pop'].float()+1
    c=counts(train, .96 if movie else 1.)
    if trial==6:
        c=1.9*c+.1*c.T
    else:
        if trial in (8,9,10):
            c=c+context(train)*(.5 if movie else 1.)
        c=c+c.T
    s=(c*(80 if movie else 10)/(p[:,None]*p).sqrt()).log1p()
    if trial==9:
        s=s+F.normalize(s)@F.normalize(s).T*2
    s=s*(3 if movie else 2.7)+semantic(train)*(1.5 if movie else 4.)
    prior=p.log()*((.55 if movie else .35) if trial in (7,8) else (.95 if movie else .8))
    return Hybrid(family,train,prior,s,.68 if trial==10 else .93,.22),.002,['directional transitions','weaken popularity','expand short prefix pairs','second-order profile similarity','expanded graph, recent query'][trial-6]
