import torch
import torch.nn.functional as F
from wave2 import Fusion

class Propagate(Fusion):
    def __init__(self,family,train,args,hop=0,trend=0,norm=0):
        super().__init__(family,train,*args)
        self.norm=norm
        if hop:
            # Compare item neighborhoods through well observed anchors.
            anchors=train['pop'].topk(320).indices
            a=(self.sim[:,anchors]-args[2]*self.semantic@self.semantic[anchors].T).clamp_min(0)
            a=F.normalize(a)
            self.sim.addmm_(a,a.T,alpha=hop)
        if trend:
            lengths=(train['x']>=0).sum(1).float()
            maturity=lengths/lengths.mean()
            mass=torch.zeros_like(self.base).scatter_add_(0,train['y'],maturity)
            self.base.add_(trend*((mass+3)/(train['pop']+3)).log())
    def forward(self,x):
        w=self.weights(x)
        table=self.emb.weight
        if self.family=='slm':
            table=table+self.projection(self.text)
        h=(table[x.clamp_min(0)]*w[:,:,None]).sum(1)
        if self.norm:
            h=F.normalize(h)*self.norm
        if self.family=='gr':
            first=self.coarse(h).log_softmax(1)
            fine=self.fine(h).view(-1,self.groups,self.slots)
            cond=fine.masked_fill(self.invalid,-torch.inf).log_softmax(2)
            neural=(first[:,:,None]+cond).flatten(1).index_select(1,self.code)
        elif self.family=='slm':
            neural=h@table.T
        else:
            neural=self.readout(self.tower(h))
        z=self.prior(x,w)+self.scale*neural
        return z.scatter(1,x.clamp_min(0),torch.where(x>=0,-1e4,z.gather(1,x.clamp_min(0))))

def build(domain,family,trial,train):
    args={'music':(1,7,2,.95,1,.4,.4,1),
          'instruments':(1,2,3,.95,1,.45,1,1),
          'ml100k':(.9,8,2,.85,.85,.5,.25,1)}[domain]
    hop,trend,norm,scale=[
        (3,0,0,.65),
        (6,0,0,.65),
        (0,1,0,.65),
        (2,.6,0,.65),
        (0,0,2,1.)][trial-11]
    return Propagate(family,train,(*args,scale),hop,trend,norm),.006,f'Use shared neighbor similarity {hop}, mature history frequency lift {trend}, hidden length {norm} (0 is unconstrained)'
