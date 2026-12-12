import torch
from wave3 import Local
from wave1 import pool

class Blend(Local):
    def __init__(self,t,fam,cfg,coarse,semantic_codes,late,neighbors):
        super().__init__(t,fam,*cfg,coarse=coarse,width=56)
        if fam=='gr' and semantic_codes:
            # Remap learned IDs and all associated tables before conditional decoding.
            o=self.order
            self.base=self.base[o]
            self.txt=self.txt[o]
            self.aff=self.aff[o][:,o]
        self.semantic_codes=fam=='gr' and semantic_codes
        n=self.n
        y=t['y']
        length=(t['x']>=0).sum(1).float()
        freq=y.bincount(minlength=n).float()
        # Ratio of exposure under longer histories to average exposure.
        weight=(length/(length.mean()+.01)).sqrt()
        count=y.bincount(weights=weight/weight.mean(),minlength=n)
        offset=late*((count+4)/(freq+4)).log()
        self.register_buffer('offset',offset[self.order] if self.semantic_codes else offset)
        if neighbors:
            # Average over the strongest outgoing edges to add two-step evidence.
            val,idx=self.aff.topk(12,dim=1)
            val=val/(.02+val.sum(1,keepdim=True))
            second=torch.zeros_like(self.aff)
            for i in range(12):
                second.addcmul_(val[:,i:i+1],self.aff.index_select(0,idx[:,i]))
            self.aff=self.aff+neighbors*second
    def extra(self,x,w):
        return super().extra(x,w)+self.offset
    def forward(self,x):
        if not self.semantic_codes: return super().forward(x)
        x=torch.where(x>=0,self.inv[x],-1)
        return super().forward(x)[:,self.inv]

def build(domain,family,trial,train):
    m=domain=='ml100k'
    inst=domain=='instruments'
    cfg=(.7,0,88,.83,.9,.6,2.,45,.62,5.) if m else ((.9,2,36,.92,.81,.25,2.3,12,.65,5.) if inst else (.9,2,45,.94,.86,.38,2.3,18,.55,5.))
    coarse=1. if m or inst else 3.
    sem=m or inst
    late,neighbors,lr=[(0.,0.,.005),(1.5,0.,.006),(0.,1.,.006),(.75,2.,.006),(2.,.5,.009)][trial-16]
    if trial==19: sem=not sem
    return Blend(train,family,cfg,coarse,sem,late,neighbors),lr,f'Test a smoothed long-history popularity adjustment {late} and sparse two-step graph evidence {neighbors} with wider neural embeddings. GR semantic codes={sem}, coarse scale={coarse}.'
