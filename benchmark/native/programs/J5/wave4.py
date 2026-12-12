from wave3 import Mix,semantic
from wave2 import diffuse
from wave1 import graph

def build(domain,family,trial,train):
    j=trial-16
    if domain=='ml100k':
        a=[.7,.75,.68,.72,.65][j]
        d=[.89,.88,.92,.9,.85][j]
        g=graph(train,decay=[.82,.9,.93,.8,.88][j],reverse=[.35,.55,.5,.45,.6][j],alpha=a,shrink=[3,5,8,3,1][j])
        scale=[125,210,105,170,80][j]
        smooth=[3.5,3.7,3.4,3,3.1][j]
        p=[1.02,1.17,1.06,1.15,.98][j]
        aux=None
        linear=0.
        diffusion=0
    else:
        inst=domain=='instruments'
        a=[.44,.42,.48,.46,.4][j]
        d=[.9,.83,.88,.94,.85][j]
        g=graph(train,decay=d,reverse=[.55,.45,.7,.75,.35][j],alpha=a,shrink=[3.,2.,4.,3.,5.][j])
        diffusion=([2.2,1.7,2.8,1.4,2.3] if inst else [1.6,1.,2.5,.7,1.4])[j]
        g+=diffusion*diffuse(g,k=[48,24,64,32,16][j])
        scale=([24,20,36,30,18] if inst else [10,8,13,15,9])[j]
        smooth=([1.7,1.5,1.8,1.6,1.8] if inst else [1.4,1.6,1.3,1,1.4])[j]
        p=([.64,.52,.7,.74,.52] if inst else [.48,.35,.55,.63,.4])[j]
        aux=semantic(train)*([3.1,2.5,2.,4.,3.5] if inst else [6.,5.,7.,5.5,6.5])[j]
        linear=0. if inst else [.95,1.,.85,1.,1.1][j]
    model=Mix(family,train,g,scale,p,d,neural=[.18,.2,.16,.26,.21][j],drop=.4,smooth=smooth,aux=aux,linear=linear)
    return model,.004,f'Domain-specific graph normalization {a}, shrink popular items with log-pop coefficient {p}, history decay {d}, diffusion {diffusion}, graph scale {scale}.'
