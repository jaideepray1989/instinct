import torch
from wave1 import Model,graph,pairs
from wave2 import mix

def late(t):
    n=len(t['pop'])
    y=torch.bincount(t['y'],minlength=n).float()
    x=t['x']
    seen=torch.bincount(x[x>=0],minlength=n).float()
    pop=t['pop'].float()
    return ((y+2)/(pop+2)).log() - ((seen+5*seen.sum()/pop.sum())/(pop+5)).log()

def smooth(g,w):
    top,ind=g.topk(24,dim=1)
    u=top/top.sum(1,keepdim=True).clamp_min(1.e-6)
    m=torch.sparse_coo_tensor(torch.stack((torch.arange(len(g)).repeat_interleave(24),ind.flatten())),u.flatten(),g.shape)
    z=torch.sparse.mm(m,g)
    z.fill_diagonal_(0.)
    return g+w*z

def build(domain,family,trial,train):
    inst=domain=='instruments'
    slope,diff,p,w,r,rec={11:(.8,0,.8,5,8,.85),12:(1.7,0,.85,5,8,.85),13:(0,2,.8,5,8,.85),14:(0,5,.6,6,4,.9),15:(.6,1,1.,3,4,.92)}[trial]
    g=graph(train,.8,.25,r)
    if diff:g=smooth(g,diff)
    if inst:g=mix(train,g,.85)
    m=Model(train,family,g,p,w,rec,.35)
    if slope:m.bias=m.bias+slope*late(train)
    return m,.006,f'Use sparse two-hop graph mass {diff} to generalize, target vs history frequency trend {slope} to emphasize late items, and graph weight {w}.'
