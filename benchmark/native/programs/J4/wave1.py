import torch
from torch import nn
import torch.nn.functional as F
from starter import NextItem

def counts(train, decay=1., ties=False):
    x,y=train['x'],train['y']
    n=len(train['pop'])
    r,c=(x>=0).nonzero(as_tuple=True)
    a=torch.zeros(n,n)
    a.index_put_((x[r,c], y[r]), decay**(19-c.float()), accumulate=True)
    if ties:
        _,g=torch.unique(x,dim=0,return_inverse=True)
        z=torch.zeros(g.max()+1,n)
        z.index_put_((g,y),torch.ones_like(y,dtype=torch.float),accumulate=True)
        # Only groups with 2+ labels.
        z=z[z.sum(1)>1]
        a+=.5*z.T@z
    return a.fill_diagonal_(0)

class Mix(nn.Module):
    def __init__(self,family,t,mat,pop,scale,decay=.94,neural=.55,recipe=3):
        super().__init__()
        self.net=NextItem(family,recipe,t)
        self.register_buffer('mat',mat)
        self.register_buffer('bias',pop)
        self.scale=scale
        self.decay=decay
        self.neural=neural
    def forward(self,x):
        w=(x>=0).float()*self.decay**torch.arange(19,-1,-1).float()
        w=w/w.sum(1,keepdim=True).clamp_min(1).sqrt()
        s=F.embedding_bag(x.clamp_min(0),self.mat,mode='sum',per_sample_weights=w)
        return self.bias+self.scale*s+self.neural*self.net(x)

def build(domain,family,trial,train):
    p=train['pop'].float()
    a=counts(train)
    q=(p+2).sqrt()
    m=(a+a.T)/q[:,None]/q
    if trial==2:
        return Mix(family,train,m,(p+.5).log()*.85,7),.008,'Add smoothed popularity and bidirectional history-target cosine to a regularized 20-item neural encoder.'
    if trial==3:
        return Mix(family,train,m.log1p(),(p+.5).log()*.55,15,.995,.45,11),.006,'Reduce popularity, compress large associations and use nearly uniform history with recipe 11.'
    if trial==4:
        v=F.normalize(train['text']-train['text'].mean(0))
        return Mix(family,train,m+.4*(v@v.T).clamp_min(.2).sub(.2),(p+.5).log()*.75,10,.88),.008,'Combine title similarity above threshold with recent collaborative cosine.'
    b=a+a.T
    v=F.normalize(b/q)
    return Mix(family,train,m+.5*(v@v.T),(p+.5).log()*.75,9,.94),.006,'Use second-order neighborhood similarity to connect items with shared cooccurrences.'
