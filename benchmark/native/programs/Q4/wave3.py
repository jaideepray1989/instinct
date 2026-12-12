import torch
from wave2 import graph,Fusion

def model(domain,family,t,dec,query,sym,ties,hop,power,pop,sharp,degree,scale=.3,lr=.004):
    C=graph(t,dec,sym,ties,hop,3,power)
    if degree:
        d=C.sum(1)
        C=C*((d.mean()+1)/(d[:,None]+1)).pow(degree)
    C=C.pow(sharp)
    C=C/C.mean().clamp_min(1e-7)
    return Fusion(domain,family,t,query,pop=pop,scale=scale,table=3*C),lr,f'Train and query decay {dec}/{query}, reverse {sym}, tie {ties}, hop {hop}, degree norm {degree}, exponent {sharp}, power {power}, bias {pop}'
def build(domain,family,trial,train):
    cfg=[
        (.93,.93,0,0,0,.65,.7,1,0),
        (.7,.72,.04,0,0,.6,.65,1,0),
        (.98,.99,.03,0,0,.6,.68,1.35,0),
        (.94,.94,.04,0,0,.65,.65,1,1),
        (.9,.97,0,0,0,.8,.92,1.3,.5)
    ] if domain!='instruments' else [
        (.98,.98,1,3,1,.65,.72,1,0),
        (.86,.86,1,1,2,.65,.7,1,0),
        (.99,.99,1,1,1,.65,.7,1.5,0),
        (.95,.95,1,1,1,.65,.7,1,1),
        (.97,.98,2,1,3,.8,.88,1.2,.5)]
    return model(domain,family,train,*cfg[trial-11])
