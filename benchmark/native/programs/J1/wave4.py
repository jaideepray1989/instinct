from wave3 import Local

def build(domain,family,trial,train):
    if domain=='ml100k':
        args=dict(k=4,global_mix=.2,decay=.28,diffuse=2.,alpha=.5,sim=.2,popular=.05,neural=.18)
        changes=[
           dict(k=3,symmetric=.12,decay=.39),
           dict(k=5,diffuse=4.,shrink=7.,decay=.35),
           dict(alpha=.37,neural=.12,popular=.03),
           dict(k=5,global_mix=.35,diffuse=6.,alpha=.58,symmetric=.4),
           dict(k=4,diffuse=3.,neural=.5 if family=='dnn' else .11,popular=.16,alpha=.59)
        ]
    else:
        args=dict(k=9,global_mix=.8,decay=.2,diffuse=4.,shrink=6.,alpha=.38,sim=2.7,popular=.08,neural=.27)
        changes=[
           dict(diffuse=9.,shrink=10.,alpha=.47),
           dict(k=12,decay=.1,diffuse=6.,sim=1.,neural=.15),
           dict(k=7,global_mix=1.2,diffuse=5.,sim=4.5,alpha=.32,shrink=3.),
           dict(k=10,decay=.25,diffuse=3.,symmetric=.55,together=4.,alpha=.48,popular=.02),
           dict(k=8,decay=.16,diffuse=6.,sim=2.,neural=.45 if domain=='instruments' else .16,popular=-.1)
        ]
    args.update(changes[trial-16])
    return Local(family,train,**args),.011,"Domain-specific lag, smoothing and calibration "+str(args)
