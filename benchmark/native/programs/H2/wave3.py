from wave1 import Hybrid,titles,pairs
from wave2 import graph
import torch

def build(domain,family,trial,train):
    p=train['pop'].float()+1
    ml=domain=='ml100k'
    ins=domain=='instruments'
    dec,back,alpha,r,b,g,t=[
        (.92,0,.5,.95,.75,2,4),
        (.75,.1,.55,.75,.75,2,4),
        (.90,.15,.7,.93,.85,2,4),
        (.88,.2,.5,.90,.95,1.25,2),
        (.95,.1,.55,.98,.8,1.6,4)
    ][trial-11]
    q=p
    if trial==15:q=torch.bincount(train['y'],minlength=len(p)).float()+1.
    m=graph(train,dec,back,alpha,0)
    prior=m*g+titles(train).square()*t
    return Hybrid(family,train,prior,q.log()*b,r,.22),.002,f"Forward-heavy graph decay {dec}, reverse {back}, popularity exponent {alpha}, history decay {r}, bias {b}, target frequency {trial==15}"
