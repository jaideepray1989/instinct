from wave1 import *

def prior(t,beta,co,txt,pop,rev,w,decay,blend=.5,source=.5):
    a=matrix(t,w,decay)
    a=(a+rev*a.T)*(2/(1+rev))
    p=t['pop'].float()+1
    q=torch.bincount(t['y'],minlength=len(p)).float()+1
    k=a/p[None,:]**beta/p[:,None]**source
    v=F.normalize(t['text']-t['text'].mean(0))
    k=co*torch.log1p(k)+txt*(v@v.T).clamp_min(0).square()
    k.fill_diagonal_(0)
    return k,pop*((1-blend)*p.log()+blend*q.log())

def build(domain,family,trial,train):
    j=trial-6
    if domain=='ml100k':
        opts=[(.4,11,.5,.9,.3,8,.88,.78),(.35,12,0,.8,0,4,.65,.60),(.4,8,0,1,.05,20,.98,.92),(.5,20,1,.85,.5,5,.8,.7),(.3,7,.4,.9,1,20,.9,.84)]
    else:
        music=domain=='music'
        opts=[(.5,10,3,.65,.25,20,1,.97),(.45,12,2,.7,1,20,1,1),(.55,14,4,.65,1,20,.95,.85),(.4,10,1,.9,0,20,1,.95),(.55,13,2,.6,2,20,1,.98)]
    *args,r=opts[j]
    k,b=prior(train,*args,blend=[.5,0,.3,.8,0][j])
    return Combo(train,family,k,b,r,.26,.65),.0025,f"Vary direction, pair window and target popularity {opts[j]}; smaller neural step to reduce memorization"
