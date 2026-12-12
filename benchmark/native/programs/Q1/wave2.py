import torch
from wave1 import Hybrid,edges

class Fusion(Hybrid):
    def __init__(self,family,train,prior,graph,title,rec,decay,power,reverse,soft,scale=.65):
        super().__init__(family,train,prior=prior,rec=rec,scale=scale)
        c=edges(train,decay)
        c=c+reverse*c.T
        p=(train['pop'].float()+2)**power
        s=(c/p[:,None]/p[None,:]).fill_diagonal_(0)
        s=s/s.max(1).values.mean().clamp_min(1e-6)
        if soft:
            s=(s*soft).log1p()/torch.tensor(soft+1.).log()
        self.register_buffer('sim',torch.addmm(graph*s,self.semantic,self.semantic.T,alpha=title))

def build(domain,family,trial,train):
    variants={
    'ml100k':[
    (1,10,2,.85,.95,.4,1,0),
    (1,9,2,.86,.85,.5,.25,1),
    (.9,8,3,.7,.65,.45,1,2),
    (.85,12,2,.91,1,.55,1,4),
    (1,10,1,.85,.85,.6,0,3)],
    'instruments':[
    (1,4,4,.95,1,.25,1,0),
    (1,5,3,.95,1,.4,.25,1),
    (1,3,6,.8,.7,.5,1,2),
    (1,2,2,1,1,.55,1,4),
    (1,6,2,1,1,.6,0,3)],
    'music':[
    (1,9,2,1,1,.25,1,0),
    (1,8,3,.95,1,.4,.25,1),
    (1,7,3,.8,.7,.5,1,2),
    (.9,8,2,1,1,.55,1,4),
    (1,7,2,1,1,.6,0,3)]}
    args=variants[domain][trial-6]
    return Fusion(family,train,*args),.005,'Test degree correction and log saturation of forward/reverse affinities. (prior,graph,title,recency,decay,power,reverse,saturation)='+str(args)
