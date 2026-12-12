from wave1 import graph,Model
from wave2 import mix
from wave3 import smooth,late

def build(domain,family,trial,train):
    options={
        'ml100k':[
            (.82,.2,7,.5,.84,6,0,0,0,.3),
            (.8,.25,6,.5,.94,7,0,0,0,.3),
            (.75,.35,4,.5,.89,6,0,0,0,.45),
            (.82,.2,8,.5,.84,6,0,0,0,.5),
            (.82,.25,9,.6,.87,7,0,0,0,.35)],
        'music':[
            (.82,.25,6,.5,.90,7,3,0,0,.3),
            (.83,.35,8,.5,.93,7,7,0,0,.3),
            (.78,.25,5,.5,.88,7,3,0,0,.4),
            (.83,.15,10,.5,.94,8,4,0,0,.45),
            (.88,.2,12,.6,.96,8,2,0,0,.35)],
        'instruments':[
            (.82,.25,6,.5,.90,3,3,.85,.7,.35),
            (.85,.4,6,.5,.95,3,4,1.3,.9,.4),
            (.8,.25,5,.5,.92,3,2,.8,.5,.6),
            (.85,.5,8,.5,.95,4,4,.6,1.,.45),
            (.9,.4,5,.6,.97,3,2,.8,.6,.35)]}
    d,s,r,e,a,w,h,t,b,n=options[domain][trial-16]
    g=graph(train,d,s,r,e)
    if h:g=smooth(g,h)
    if t:g=mix(train,g,t)
    p=.65 if domain!='instruments' else 1.
    m=Model(train,family,g,p,w,a,n)
    if b:m.bias=m.bias+b*late(train)
    return m,.006,f'Adjust graph emphasis by sparsity. Decay {d}/{a}, reverse {s}, reg {r}, degree exponent {e}, graph {w}, two-hop {h}, title {t}, trend {b}, neural {n}.'
