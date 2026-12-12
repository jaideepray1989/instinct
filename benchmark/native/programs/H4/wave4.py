from wave3 import mix
import torch
import torch.nn.functional as F

def build(domain,family,trial,train):
    ins=domain=='instruments'
    film=domain=='ml100k'
    d,e,r=(1,.77,1) if ins else (.89,.8,.65)
    p,a,s=[(.45,.55,0),(.95,.45,0),(.75,.5,2.5),(.7,.5,0),(.8,.65,0)][trial-16]
    if ins:
        p=[.9,1.2,.85,.8,1][trial-16]
        s*=.3
    m=mix(domain,family,train,d,e,r,alpha=a,p=p,s=s)
    if trial==19:
        z=F.normalize(m.sim)
        m.sim+=2.5*(z@z.T)
    if trial==20:
        pop=train['pop'].float()+1
        m.sim*=((pop/pop.mean())**.25)[:,None]
    return m,.003,f'Moderate recency with prior {p}, popularity correction {a}, title {s}, cosine diffusion {trial==19}, source reweighting {trial==20}'
