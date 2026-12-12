from wave2 import Fast,counts
import torch

def build(domain,family,trial,train):
    if domain=='ml100k':
        configs=[(.83,0,.52,.45,.35,6,.6,6,.4),(.83,0,.52,.45,.35,6,.6,6,1.),(.83,0,.52,.45,.35,6,.6,6,2.),(.86,0,.55,.55,.3,9,.8,8,0),(.8,0,.48,.45,.45,5,.6,12,.75)]
    elif domain=='music':
        configs=[(.99,1,.4,.2,0,3,.65,5,.5),(.99,1,.4,.2,0,3,.65,5,1.),(.99,1,.4,.2,0,3,.65,5,2.),(.99,.6,.4,.1,.55,3,.5,6,0),(.99,1,.45,.2,0,4,.5,12,0)]
    else:
        configs=[(.96,1,.45,.55,.25,2,1.2,4,.5),(.96,1,.45,.55,.25,2,1.2,4,1.),(.96,1,.45,.55,.25,2,1.2,4,2.),(.99,.4,.45,.55,.4,2,1.,6,0),(.94,.75,.5,.6,0,2,1.3,3,-.35)]
    *a,trend=configs[trial-16]
    model=Fast(family,train,*a)
    if trend:
        c=counts(train,.95)
        model.prior.add_(trend*((c.sum(0)+4).log()-(c.sum(1)+4).log()))
    return model,.003,f"Adjust for items occurring later in sequences using smoothed log incoming/outgoing ratio at weight {trend}. Graph, title and neural settings {a}"
