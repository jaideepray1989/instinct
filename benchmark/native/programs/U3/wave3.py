from wave2 import *

class TrendNet(PairNet):
    def __init__(self,f,t,c,trend,graph,mask):
        super().__init__(f,t,*c)
        self.mask=mask
        x,y=t['x'],t['y']
        n=len(self.lp)
        src=x[:,-3:].flatten()
        freq=src[src>=0].bincount(minlength=n).float()
        tgt=y.bincount(minlength=n).float()
        self.bias=trend*((tgt+3).log()-(freq/(freq.sum()/len(y))+3).log())
        if graph:
            # Second-hop evidence through strongest neighbors.
            self.a.fill_diagonal_(0)
            v,i=self.a.topk(24)
            self.a.add_(F.embedding_bag(i,self.a,mode='sum',per_sample_weights=F.normalize(v,p=1)),alpha=graph)
    def forward(self,x):
        z=super().forward(x)
        if self.training:
            if self.mask:
                row,col=torch.where(x>=0)
                z=z.index_put((row,x[row,col]),z.new_tensor(-1e4))
            return z
        return z+self.bias

def build(domain,family,trial,train):
    if domain=='ml100k':
        c=(20,10,.55,.75,0,.25,.25,.8,2,50)
        alt=(12,8,.5,.65,0,.1,.25,.82,1,60)
    elif domain=='music':
        c=(12,10,.25,.4,2,0,.3,.9,1,15)
        alt=(15,12,.35,.5,1,.1,.25,.92,1,28)
    else:
        c=(10,8,.25,.5,1,.45,.5,.9,1,5)
        alt=(15,10,.35,.5,2,.55,.4,.9,1,8)
    cfg=[(c,.7,0,True),(c,0,1,False),(c,.6,1,True),(alt,1.4,.4,True),(alt,0,.5,True)][trial-11]
    return TrendNet(family,train,*cfg),.012,'Estimate target versus prefix frequency shift, propagate neighbors and mask training repeats '+str(cfg)
