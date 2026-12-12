from wave3 import Net,graph,torch,F,kernel,title,ties

def build(domain,family,trial,train):
    p=train['pop'].float()
    ins=domain=='instruments'
    d,g={'ml100k':(.61,.74),'music':(.42,.92),'instruments':(.84,.82)}[domain]
    power,adj,stage,rev=[
        (.3,0,0,1.),
        (.9,0,0,1.),
        (.55,8,0,1.),
        (.55,0,.8,1.),
        (.55,0,0,4.)
    ][trial-16]
    a=graph(train,g,rev)
    if ins:a=ties(a,train)
    h=kernel(a,p,.3).mul_(9 if ins else 11)
    if adj:
        a.div_((a.sum(1,keepdim=True)+5).sqrt()).div_((p+3).sqrt())
        h.add_(a,alpha=adj)
    if ins:
        h.add_(title(train),alpha=3)
        power+=.1
    h.add_((p+.6).log(),alpha=power)
    if stage:
        y=train['y']
        late=torch.bincount(y,weights=(train['x']>=0).sum(1).float()/20,minlength=len(p))
        h.add_(((late+1)/(p+3)).log(),alpha=stage)
    return Net(family,train,h,d,.5),.004,f"Recency tuned by domain, popularity {power}, direct graph {adj}, late-event prior {stage}, reverse {rev}"
