from wave2 import *

def graph(t,d,decay,mix,extra=True):
    p=t['pop'].float()+1
    c=counts(t,decay)
    if extra:
        c=c+context(t)*(.5 if d=='ml100k' else 1.)
    c=(1+mix)*c+(1-mix)*c.T
    return c/(p[:,None]*p).sqrt()

def build(domain,family,trial,train):
    i=trial-11
    p=train['pop'].float()+1
    if domain=='ml100k':
        decay=[.44,.78,.67,.68,.77][i]
        c=graph(train,domain,[.96,.67,.85,.93,.97][i],[0,.1,.65,0,.15][i],False)
        mat=(80*c).log1p()*3+semantic(train)*1.4
        prior=p.log()*.95
        if i==3:
            prior+=.8*((torch.bincount(train['y'],minlength=len(p))+2)/p).log()
        if i==4:
            prior-=.65*(1+mat.mean(0)).log()
        idea=['last events','local pairs','directional local','target propensity','discount broad associations'][i]
    else:
        music=domain=='music'
        c=graph(train,domain,1.,[0,.5,0,0,.2][i])
        decay=[1.,.9,.95,.95,.85][i] if music else [.8,.75,.85,.82,.8][i]
        mat=(10*c).log1p()*[3.5,3.1,2.7,2.7,3.2][i]+semantic(train)*[3.,4.,4.,4.,6.][i]
        prior=p.log()*(.35 if music else .85)
        if i in (2,3,4):
            # A minimum total frequency can make low counts informative in a sparse catalog.
            prior+=((6-p).clamp_min(0))*[0,0,.45,1.,.65][i]
        idea=['emphasize cooccurrence','directional mix','small rare boost','large rare boost','rare boost plus titles'][i]
    return Hybrid(family,train,prior,mat,decay,.24),.0015,idea
