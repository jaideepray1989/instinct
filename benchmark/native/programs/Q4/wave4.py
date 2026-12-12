import torch
from wave3 import model

def build(domain,family,trial,train):
    i=trial-16
    if domain=='ml100k':
        dec,q,sym,sharp,trend=[
            (.47,.48,.025,1,0),(.63,.53,0,1.15,0),(.53,.72,0,1,0),
            (.65,.65,.04,1,.45),(.68,.64,0,1.2,.85)][i]
        cfg=(dec,q,sym,0,0,.60,.65,sharp,0)
    elif domain=='music':
        dec,q,sym,sharp,trend=[
            (.48,.48,.01,1,0),(.68,.72,0,1.25,0),(.88,.94,0,1,.4),
            (.8,.8,0,1,.85),(.75,.75,.02,1.3,.5)][i]
        cfg=(dec,q,sym,0,0,.64,.7,sharp,0)
    else:
        dec,q,sym,sharp,trend=[
            (.96,.96,1,1.35,.4),(.92,.92,1,1.2,.85),(.96,.96,1,1.3,-.35),
            (.95,.95,.5,1.45,0),(.92,.92,1,1.2,0)][i]
        cfg=(dec,q,sym,1,1,.65,.7,sharp,0)
    scale=.5 if domain=='instruments' else .24
    m,lr,note=model(domain,family,train,*cfg,scale=scale,lr=.003)
    if trend:
        n=len(train['pop'])
        target=torch.bincount(train['y'],minlength=n).float()
        x=train['x']
        exposed=torch.bincount(x[x>=0],minlength=n).float()
        exposed=exposed*(target.sum()/exposed.sum())
        m.bias+=trend*((target+5)/(exposed+5)).log().clamp(-2,2)
    return m,lr,note+f', target vs history log ratio {trend}, residual {scale}'
