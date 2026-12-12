from wave2 import graph,semantic,Model
def build(domain,family,trial,train):
    movie=domain=='ml100k'
    inst=domain=='instruments'
    p=(train['pop'].float()+1).log()
    d,b,k,s,t,w,prior={
      11:(.8,0.,1.7,.3,0.,.8,1.),
      12:(.58,.1,1.85,.2,.4,.6,1.),
      13:(.35,.15,2.,.13,.5,.38,1.),
      14:(.72,.3,2.6,.22,.6,.72,.85),
      15:(.9,.1,2.,.6,.25,.9,1.15)
    }[trial]
    if inst:
        d=.94+.05*d
        w=.8+.18*w
        b=3*b
        s*=2
    a=graph(train,d,b,40 if movie else 10,s)
    if t: a=a*k+t*{'ml100k':1.,'instruments':1.,'music':5.}[domain]*semantic(train)
    else: a=a*k
    return Model(family,train,a,p*prior,.22,w,1,.65 if movie else .5),.003,f'Directional lift with train decay {d:.2f}, reverse {b:.2f}, gain {k}, support {s}, title {t}, test decay {w:.2f}, popularity {prior}'
