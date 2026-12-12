import torch
from wave1 import Model,links,semantic

def graph(train,d=.95,back=1.,smooth=30.,strength=.3):
    a=links(train,d)
    a=a+back*a.T
    r=a.sum(1)+smooth
    c=a.sum(0)+smooth
    prior=c/c.sum()
    expected=r[:,None]*prior[None,:]
    return (a/(expected+strength)).log1p_()

def build(domain,family,trial,train):
    movie=domain=='ml100k'
    p=(train['pop'].float()+1).log()
    title={'ml100k':2.,'instruments':1.,'music':4.}[domain]*semantic(train)
    d,b,k,s,t,w={
      6:(.96,1.,1.,.3,0.,.95),
      7:(.96,1.,2.,.3,1.,.95),
      8:(.83,.2,1.6,.3,.6,.8),
      9:(1.,1.,2.,1.,.65,1.),
      10:(.92,1.,2.6,.08,.45,.9)
    }[trial]
    a=graph(train,d,b,40 if movie else 10,s)
    return Model(family,train,k*a+t*title,p,.25,w,1,.65 if movie else .5),.003,f'Log smoothed pair lift, train decay {d}, reverse {b}, weight {k}, support correction {s}, title {t}, inference decay {w}'
