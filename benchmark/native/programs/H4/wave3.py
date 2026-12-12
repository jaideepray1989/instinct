from wave2 import Mix,counts
import torch

def mix(domain,family,t,d,e,rev,alpha=.5,k=1,p=.7,c=None,scale=.45,s=0):
    m=Mix(family,t,p,s=s,scale=scale,decay=e)
    a=counts(t,d)
    a=a+rev*a.T
    pop=t['pop'].float()+k
    norm=(pop.mean()/pop)**alpha
    b=a*norm[:,None]*norm
    if c is None: c=1.35 if domain=='ml100k' else 2.7
    sim=c*torch.log1p(b)
    m.sim=sim if m.sim is None else m.sim+sim
    return m

def build(domain,family,trial,train):
    d,e,r=[(.7,.7,.6),(.45,.45,.6),(.8,.65,0),(1,.65,1),(.68,.9,1)][trial-11]
    return mix(domain,family,train,d,e,r),.003,f'Separate evidence recency {d} and query recency {e}, reverse weight {r}'
