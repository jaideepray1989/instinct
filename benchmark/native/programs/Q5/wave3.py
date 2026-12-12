from wave2 import Fast

def build(domain,family,trial,train):
    if domain=='ml100k':
        configs=[(.72,0,.4,.45,0,4,.8,10),(.9,0,.48,.3,0,6,.7,20),(.8,0,.55,.5,.5,7,.7,5),(.83,0,.5,.15,0,3,.5,25),(.92,0,.3,.3,0,3,.6,15)]
    elif domain=='music':
        configs=[(.99,1,.5,.25,.9,2,.7,6),(.95,.5,.4,.15,1.6,2,.65,10),(.98,1,.5,0,.35,2,.7,3),(.99,1,.35,.3,0,3,.7,5),(.99,1,.55,.25,2,2,.7,10)]
    else:
        configs=[(.99,1,.5,.45,.5,2,1.3,3),(.95,.5,.4,.35,1.4,2,.85,8),(.98,1,.5,.25,0,2,1,3),(.99,1,.35,.5,0,2,1.4,6),(.99,1,.55,.65,1,2,1.2,5)]
    a=configs[trial-11]
    return Fast(family,train,*a),.0035,f"Directed short context for movies or less popular Amazon neighbors. Decay, reverse, norm, prior, semantic, gain, neural, smoothing {a}"
