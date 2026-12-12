from wave1 import Hybrid,titles,pairs
import torch

def build(domain,family,trial,train):
    p=train['pop'].float()+1
    i=trial-16
    if domain=='music':
        dec,r,back,alpha,b,g,t=.87,.90,.1,.75,.8,2.,4.
    elif domain=='ml100k':
        dec,r,back,alpha,b,g,t=.84,.86,.18,.57,.75,2.,4.
    else:
        dec,r,back,alpha,b,g,t=.91,.93,.28,.52,1.,1.3,2.5
    smooth,source,title,weight,scale=[
        (1,.5,1.,.14,1.),(.35,.5,1.,.2,1.),(1.,.25,1.,.22,1.),
        (1.,.5,1.8,.2,1.),(1.,.5,.6,.18,1.4)
    ][i]
    m=pairs(train,dec)
    m=(m+back*m.T)*(2/(1+back))
    m=m*(20/p[:,None])**source*(20/p)**alpha
    prior=(m*smooth).log1p()*(g*scale/smooth**.5)+titles(train).square()*(t*title)
    return Hybrid(family,train,prior,p.log()*b,r,weight,width=24),.002,f"Domain-adjusted directional graph. Log compression input {smooth}, source exponent {source}, title factor {title}, neural weight {weight}, graph factor {scale}"
