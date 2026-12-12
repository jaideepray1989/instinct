from wave1 import Net, graph, torch, F

def augment(a,t):
    x=t['x']
    # Add within-prefix pairs, with less weight for long prefixes.
    q=torch.zeros_like(a)
    for lag in range(1,20):
        i=x[:,:-lag]
        j=x[:,lag:]
        r,c=(i>=0).nonzero(as_tuple=True)
        q.index_put_((i[r,c],j[r,c]),1/(x[r].ge(0).sum(1).float()+1),accumulate=True)
    a.add_(q).add_(q.T)
    return a

def kernel(a,p,exponent=.5):
    b=a/(p+3).pow(exponent)
    u=F.normalize(b)
    return u@u.T

def title(t):
    v=F.normalize(t['text']-t['text'].mean(0))
    s=(v@v.T).clamp_min_(0)
    s.masked_fill_(s>.949,0)
    return s

def build(domain,family,trial,train):
    p=train['pop'].float()
    # Relative weights, degree correction, history decay.
    alpha,beta,gamma,eta,decay=[
        (.6,0,10,0,.93),
        (.55,0,11,.5,.93),
        (.6,0,11,.3,.69),
        (.65,2,10,.3,.94),
        (.65,1,12,.25,.93)
    ][trial-6]
    a=graph(train,.95,1.)
    if trial==10:
        a=augment(a,train)
    h=kernel(a,p,eta).mul_(gamma)
    if beta: h.add_(title(train),alpha=beta)
    h.add_((p+.6).log(),alpha=alpha)
    return Net(family,train,h,decay,.48),.004,f"Profile cosine {gamma} adjusted by degree^{eta}, decay {decay}, title {beta}, prefix pairs {trial==10}"
