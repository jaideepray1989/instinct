from wave3 import make

def build(domain,family,trial,train):
    # Separate training and query decay because holdout histories can be longer.
    if domain=='ml100k':
        configs=[
          (.85,.65,.4,2,.55,.5,.50,.35),
          (.65,.85,.4,2,.55,.5,.50,.35),
          (.76,.76,.6,2,.7,.8,.65,.25),
          (.72,.72,.35,1,.4,.5,.50,.7),
          (.78,.78,.65,2,.65,.5,.50,.18)]
    elif domain=='instruments':
        configs=[
          (.95,.82,.6,4,.55,6,.3,.35),
          (.85,1.,.6,4,.55,3,.3,.35),
          (.9,.9,1,4,.65,4,.4,.25),
          (.9,.9,.5,6,.4,4,.25,.5),
          (.9,.9,.5,3,.5,3,.3,.18)]
    else:
        configs=[
          (.95,.75,.5,3,.45,1,.3,.35),
          (.75,.95,.5,3,.45,1,.3,.35),
          (.88,.88,1,3,.4,1,.4,.25),
          (.85,.85,.35,4,.2,1,.35,.4),
          (.9,.9,.5,4,.4,1,.3,.15)]
    d,q,s,c,e,tie,beta,a=configs[trial-16]
    model=make(family,train,12,d,s,c,e,tie,False,beta,a)
    model.d=q
    return model,.01,f'Calibrate train vs query decay {d}/{q}, reverse {s}, title {c}, pop {e}, ties {tie}, target exponent {beta}, network {a}'
