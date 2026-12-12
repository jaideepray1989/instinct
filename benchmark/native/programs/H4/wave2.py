from wave1 import Mix
import torch
import torch.nn.functional as F

def counts(t,decay=1):
    n=len(t['pop'])
    x,y=t['x'],t['y']
    i,j=(x>=0).nonzero(as_tuple=True)
    return torch.bincount(x[i,j]*n+y[i],weights=decay**(19-j).float(),minlength=n*n).reshape(n,n)

def build(domain,family,trial,train):
    ml=domain=='ml100k'
    d,rev,alpha,k,p=[(1,1,.5,1,.7),(.86,.6,.5,1,.7),(1,1,.35,4,.55),(1,1,.5,2,.85),(.93,1,.45,2,.75)][trial-6]
    m=Mix(family,train,p,scale=.45,decay=d)
    a=counts(train,d)
    a=a+rev*a.T
    pop=train['pop'].float()+k
    norm=(pop.mean()/pop)**alpha
    b=a*norm[:,None]*norm
    if trial==9:
        z=F.normalize(b)
        b=b+2*(z@z.T)
    if trial==10:
        b=b/(b.mean(1,keepdim=True)+.05).sqrt()
    m.sim=(1.35 if ml else 2.7)*torch.log1p(b)
    return m,.003,f'Attenuate neural residual; distance decay {d}, reverse {rev}, exponent {alpha}, smoothing {k}, cosine diffusion {trial==9}, row scaling {trial==10}'
