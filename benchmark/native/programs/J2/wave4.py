from wave3 import *

def build(domain,family,trial,train):
    i=trial-16
    if domain=='ml100k':
        a=matrix(train,10,.92)
        boost=[3,2,1.5,2,3][i]
        a=a+a.T+boost*matrix(train,[3,5,2,3,4][i],.85)
        extra=[1,1.5,.7,2,.3][i]
        spec=[(.45,.4,8,0,.8,.6,.73),(.45,.42,7,0,.8,.35,.8),(.45,.4,8,0,.8,.7,.6),(.48,.4,7,.5,.85,.5,.75),(.45,.48,10,0,.7,.7,.83)]
        scale=.38
    else:
        a=matrix(train,20,1.)
        rev=[.25,.4,.2,.15,.35][i]
        a=(a+rev*a.T)*(2/(1+rev))
        extra=[.75,.65,1,.5,.8][i]
        if domain=='music':
            spec=[(.45,.55,12,4,.75,.8,.96),(.5,.55,13,2,.7,1.2,.94),(.45,.5,10,2,.8,1.4,.99),(.4,.52,10,3,.7,1,.9),(.5,.6,16,3,.7,1,.95)]
            scale=.2
        else:
            spec=[(.45,.55,12,4,.75,.8,.97),(.45,.55,12,6,.75,.8,.9),(.5,.55,12,5,.7,.5,.93),(.45,.5,10,4,.7,.65,.87),(.4,.55,11,5,.75,.8,.94)]
            scale=.52
        if i==3:a+=matrix(train,3,.8)
    a.add_(ties(train,len(train['pop'])),alpha=extra)
    *args,r=spec[i]
    k,b=kernel(train,a,*args,sm=[1,1,1,.5,2][i])
    return Combo(train,family,k,b,r,scale,.6),.003,f"Blend same-prefix evidence {extra} with recent transitions, domain-specific title and target weighting {spec[i]}"
