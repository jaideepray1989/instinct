import torch
import torch.nn.functional as F
from wave1 import Model,graph

def titles(t):
    z=t['text']
    z=F.normalize(z-z.mean(0))
    a=z@z.T
    a.fill_diagonal_(0.)
    a[a>.9999]=0.
    return a.clamp_min_(0.).square_()

def mix(t,g,alpha):
    a=titles(t)
    return g/g.amax(1,keepdim=True).clamp_min(1.e-6)+alpha*a

def build(domain,family,trial,train):
    d,s,r,p,w,rec,alpha={6:(.55,0.,12,.65,5,.6,0.),7:(.9,0.,24,.6,6,.95,0.),8:(.8,.25,8,.8,5,.85,.75),9:(.8,.25,8,.95,4,.9,3.),10:(.7,.1,25,.8,4,.75,10.)}[trial]
    g=graph(train,d,s,r)
    if alpha:g=mix(train,g,alpha)
    return Model(train,family,g,p,w,rec,.3),.005,f'Test more directed transitions and title transfer for sparse histories, decay {d}, reverse {s}, reg {r}, centered cosine squared weight {alpha}.'
