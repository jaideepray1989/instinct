from wave2 import Basket,config,torch,pool,F

class Graph(Basket):
    def __init__(self,f,t,hop=0,tail=0,prior=0,**kw):
        super().__init__(f,t,**kw)
        self.hop=hop
        self.a.fill_diagonal_(0.)
        if tail:
            y=t['y']
            p=self.lp.exp()
            length=(t['x']>=0).sum(1).float()
            length=(length/length.mean()).clamp_max(3.)
            rel=(torch.bincount(y,length,minlength=len(p))+3)/(torch.bincount(y,minlength=len(p))+3)
            self.adj+=tail*rel.log()
        if prior:
            self.adj+=prior*(self.lp.exp()+1).reciprocal()
    def forward(self,x):
        z=self.base(x)
        if self.training:return z
        direct=pool(x,self.a,self.k,self.d)
        if self.hop:
            w,i=direct.topk(48,1)
            second=F.embedding_bag(i,self.a,mode='sum',per_sample_weights=F.normalize(w**1.5,p=1,dim=1))
            direct=direct+self.hop*second*direct.amax(1,True)/second.amax(1,True).clamp_min(1e-6)
        out=self.net*z+self.adj+self.bias*self.lp+self.weight*torch.log1p(self.scale*direct)
        if self.txt:
            out=out+self.txt*(F.normalize(pool(x,self.text,self.k,self.d))@self.text.T)
        return out

def conf(domain,i):
    opts=config(domain,0)
    m=domain=='ml100k'
    a=domain=='instruments'
    if not m and not a:
        opts.update(k=9,d=.85,rev=.65,ties=.6)
    more=[
        dict(hop=.4),
        dict(hop=1.2,txt=.5 if m else 4,net=.35),
        dict(tail=2.,hop=.2),
        dict(k=6 if m else 20,d=.76 if m else .96,ties=4 if m or a else .4,rev=.85,bias=.15,net=.4,txt=0 if m else 3),
        dict(ties=2 if m or a else .75,hop=.3,power=.65,src=.3,txt=0 if m else 4,bias=.45,recipe=2,net=.65)
    ][i]
    opts.update(more)
    return opts

def build(domain,family,trial,train):
    opts=conf(domain,trial-11)
    return Graph(family,train,**opts),.01,'Test graph diffusion or history position prior '+str(opts)
