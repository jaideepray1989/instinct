from wave3 import Adjust
def build(domain,family,trial,train):
    if domain=='ml100k':
        base=dict(k=10,decay=.71,rev=.2,src=.25,power=.4,scale=40.,pop=.35,title=1.,center=True,hop=1.,net=.25)
        changes=[
         (dict(late=-.45),'Favor items with more recent outgoing edges'),
         (dict(title=0.,rev=.0,decay=.8,hop=.5),'Use only directed evidence with moderate decay'),
         (dict(hop=1.8,decay=.8,power=.55,pop=.45,net=.16),'Strengthen degree correction and lengthen graph memory'),
         (dict(decay=.76,sharp=1.45,pop=.5),'Emphasize individual strong transitions'),
         (dict(recipe=2,net=.45,pop=.15,title=2.,decay=.76),'Give a dropout-regularized neural head more weight')]
    elif domain=='instruments':
        base=dict(k=16,decay=.89,rev=.85,net=.28,title=3.,pop=.4,hop=1.5,power=.42,src=.35,scale=25.,late=.6)
        changes=[
         (dict(late=0.,scale=13.,power=.35),'Test two-hop evidence without the late prior'),
         (dict(hop=.65,late=.25,title=1.,pop=.55),'Reduce content and late priors for sparse products'),
         (dict(hop=.8,rev=1.,src=.15,power=.28,scale=6.,late=.3),'Further reduce normalization of rare graph links'),
         (dict(sharp=1.45,net=.2,title=4.,pop=.65),'Concentrate weight on stronger connections'),
         (dict(recipe=2,net=.45,pop=.25,title=2.,late=.35),'Give a dropout-regularized neural head more weight')]
    else:
        base=dict(k=12,decay=.85,rev=.65,net=.27,title=4.,pop=.65)
        changes=[
         (dict(late=-.55),'Favor music with more outgoing edges'),
         (dict(hop=1.5,pop=.45,title=2.,decay=.77),'Use recent diffused evidence and less title weight'),
         (dict(power=.68,src=.55,scale=220.,title=3.,pop=.75),'Discount common music more heavily'),
         (dict(sharp=1.4,scale=40.,title=4.,pop=.85),'Emphasize strong music associations'),
         (dict(recipe=2,net=.18,pop=.75,title=3.,decay=.75,rev=.35),'Add dropout and emphasize recent directed links')]
    change,desc=changes[trial-16]
    return Adjust(family,train,**{**base,**change}),.01,desc
