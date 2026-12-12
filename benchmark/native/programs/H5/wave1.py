import torch
from torch import nn
import torch.nn.functional as F
from starter import NextItem

def graph(t,decay=.95,sym=.75):
    x,y=t['x'],t['y']
    n=len(t['pop'])
    r,c=(x>=0).nonzero(as_tuple=True)
    a=torch.zeros(n,n)
    a.index_put_((x[r,c],y[r]),decay**(19-c.float()),accumulate=True)
    return a+sym*a.T

class Net(nn.Module):
    def __init__(self,f,t,prior,decay=.93,amp=.6):
        super().__init__()
        n=len(t['pop'])
        self.register_buffer('prior',torch.cat([prior,torch.zeros(1,n)]))
        self.register_buffer('w',decay**torch.arange(19,-1,-1).float())
        self.amp=amp
        self.base=NextItem(f,0,t,width=24)
        self.base.window=20
        if f=='slm':
            self.base.projection=nn.Linear(384,24,bias=False)
        self.n=n
    def forward(self,x):
        w=self.w*(x>=0)
        w=w/w.sum(1,keepdim=True).clamp_min(1)
        a=F.embedding_bag(x.masked_fill(x<0,self.n),self.prior,mode='sum',per_sample_weights=w)
        return self.amp*self.base(x)+a

def build(domain,family,trial,train):
    p=(train['pop'].float()+.6).log()
    a=graph(train)
    v=F.normalize(train['text']-train['text'].mean(0))
    s=(v@v.T).clamp(0,.95)
    s[s>.949]=0
    b=a/(a.sum(1,keepdim=True)+5).sqrt()/(train['pop']+3).sqrt()
    if trial==2:
        h=p+6*s
        msg="Log count prior plus centered title cosine"
    elif trial==3:
        h=p*.65+12*b
        msg="Shrunk symmetric cooccurrence with sublinear popularity"
    elif trial==4:
        h=p*.7+10*b+4*s
        msg="Fuse title cosine and degree-normalized transitions"
    else:
        u=F.normalize(b)
        h=p*.6+7*b+6*(u@u.T)+3*s
        msg="Add profile cosine for second order neighbors"
    return Net(family,train,h),.005,msg
