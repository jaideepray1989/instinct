import torch
import torch.nn.functional as F
from wave2 import Hybrid,pool

class Local(Hybrid):
    def __init__(self,t,fam,p,s,g,d,e,r,scale,shrink,alpha,sat,coarse=3.,width=48):
        super().__init__(t,fam,p,s,g,d,e,r,0.,scale,width)
        from wave1 import pairs
        a=pairs(t,e)
        b=a+r*a.T
        deg=(b.sum(1)+b.sum(0))*.5
        level=deg+shrink
        self.aff=b/(level[:,None].sqrt()*level.pow(alpha))*((deg.mean()+shrink)**(alpha-.5))
        self.sat=sat
        self.coarse_scale=coarse
    def extra(self,x,w):
        v=self.graph*pool(self.aff,x,w)
        return self.sat*torch.log1p(v/self.sat)
    def forward(self,x):
        w=(x>=0).float()*self.weights
        w=w/w.norm(dim=1,keepdim=True).clamp_min(.001)
        table=self.emb
        if self.fam=='slm':
            table=table+self.proj(self.txt)
        h=pool(table,x,w)
        if self.fam=='dnn':
            h=h+self.tower(h)
        h=F.normalize(self.drop(h))
        z=self.base+self.bias+self.scale*(h@F.normalize(table).T)
        if not self.training:
            z=z+self.extra(x,w)
            if self.semantic:
                z=z+self.semantic*(F.normalize(pool(self.txt,x,w))@self.txt.T)
        z=F.pad(z,(1,0)).scatter_(1,x+1,-100.)[:,1:]
        if self.fam!='gr': return z
        slots=F.pad(z,(0,(-self.n)%32),value=-100.).view(len(x),32,-1)
        first=(slots.logsumexp(2)+self.coarse_scale*self.coarse(h)).log_softmax(1)
        return (first.unsqueeze(-1)+slots.log_softmax(2)).flatten(1)[:,:self.n]

def build(domain,family,trial,train):
    m=domain=='ml100k'
    cfg=([( .65,0,65,.8,.88,.6,2.,20,.5,3.),(.7,0,75,.82,.88,.5,2.,30,.7,5.),(.7,0,125,.85,.98,.7,2.,60,.5,4.),(.65,0,60,.88,.85,.5,1.5,45,.45,8.),(.8,0,65,.75,.9,.75,2.5,100,.6,10.)] if m else
         [(.85,2,35,.95,.85,.4,2.,10,.5,3.),(.85,2,38,.94,.85,.4,2.,10,.75,5.),(.85,2,50,.94,.9,.5,2.,20,.5,4.),(.75,3,25,.96,.9,.5,1.5,5,.55,4.),(.9,2,26,.92,.75,.15,2.5,10,.6,10.)])[trial-11]
    return Local(train,family,*cfg),.007,f'Test diminishing returns to neighbor evidence, degree shrinkage and reduced cosine residual. Prior, title, graph, time decays, reverse, neural, shrinkage, degree exponent, saturation={cfg}'
