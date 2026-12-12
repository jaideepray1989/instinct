from wave3 import Graph,conf,config

def build(domain,family,trial,train):
    i=trial-16
    if domain=='music':
        opts=conf(domain,1)
        changes=[
           dict(hop=2.5,txt=3),
           dict(hop=1.5,txt=2,power=.42,src=.6,net=.25),
           dict(k=16,d=.93,rev=.9,hop=1.,txt=3),
           dict(k=7,d=.8,rev=.5,hop=.85,txt=4,recipe=2,net=.5),
           dict(hop=1.4,txt=3,net=.45,scale=30,bias=.4,power=.65,src=.35)
        ]
        idea='Test diffusion strength against broader direct context and degree scaling'
    elif domain=='instruments':
        opts=config(domain,0)
        changes=[
           dict(txt=7,net=.55,recipe=2),
           dict(txt=6,net=.65,scale=20,weight=1.6),
           dict(k=10,d=.82,txt=6,hop=.25,ties=1.5),
           dict(k=12,d=.9,txt=5,hop=.4,power=.55,rev=1.25,ties=3,bias=.4),
           dict(net=.75,txt=4,hop=.15,recipe=8 if family=='gr' else 2,scale=35)
        ]
        idea='Compare title and neural weighting with basket associations'
    else:
        opts=config(domain,0)
        changes=[
           dict(tail=1.5,txt=.5),
           dict(tail=2.5,txt=0,net=.25,bias=.4,rev=.45),
           dict(k=15,d=.88,ties=3,txt=.5,tail=1.,power=.6,bias=.4),
           dict(k=12,d=.83,ties=1.5,rev=.3,txt=0,net=.5,recipe=2),
           dict(k=10,d=.9,txt=0,net=.3,bias=.35,power=.55,scale=350,ties=2.5)
        ]
        idea='Compare late target bias without diffusion to longer direct windows'
    opts.update(changes[i])
    return Graph(family,train,**opts),.01,idea+' '+str(changes[i])
