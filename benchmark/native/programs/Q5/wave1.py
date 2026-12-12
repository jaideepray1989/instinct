import torch
from torch import nn
import torch.nn.functional as F

def bag(x,n,decay):
    w=decay**torch.arange(x.shape[1]-1,-1,-1,dtype=torch.float)
    return torch.zeros(len(x),n).scatter_add_(1,x.clamp_min(0),(x>=0)*w)

def counts(t,d):
    x,y=t['x'],t['y']
    w=(d**torch.arange(19,-1,-1,dtype=torch.float))*(x>=0)
    n=len(t['pop'])
    return torch.bincount((x.clamp_min(0)+y[:,None]*n).flatten(),w.flatten(),minlength=n*n).view(n,n).T.contiguous()

class Model(nn.Module):
    def __init__(self,f,t,dec=.9,sym=.7,power=.55,pop=.6,title=0.,strength=10.,scale=1.,smooth=2.,kernel=None):
        super().__init__()
        self.f,self.dec,self.title,self.strength,self.scale=f,dec,title,strength,scale
        p=t['pop'].float()
        n=self.n=len(p)
        self.register_buffer('prior',pop*(p+.5).log())
        self.register_buffer('text',t['text'])
        if kernel is None:
            c=counts(t,dec)
            a=c+sym*c.T
            m=(a.sum(1)+smooth)
            kernel=a/(m[:,None]**.5*m[None,:]**power)
        self.register_buffer('K',kernel)
        self.emb=nn.Parameter(torch.randn(n,48)*.1)
        if f=='dnn': self.net=nn.Sequential(nn.Linear(48,64),nn.GELU(),nn.Linear(64,48))
        if f=='slm': self.proj=nn.Linear(384,48,bias=False)
        if f=='gr':
            self.coarse=nn.Linear(48,32)
            self.register_buffer('order',t['order'])
            self.register_buffer('rev',t['order'].argsort())
        self.dropout=nn.Dropout(.2)
    def decode(self,b,base):
        table=self.emb
        if self.f=='slm': table=table+self.proj(self.text)
        h=b@table
        if self.f=='dnn': h=h+self.net(h)
        scores=base+self.scale*F.normalize(self.dropout(h))@F.normalize(table).T
        if self.f!='gr': return scores
        logits=F.pad(scores.index_select(1,self.order),(0,-self.n%32),value=-torch.inf).reshape(len(b),32,-1)
        coarse=self.coarse(F.normalize(h))+logits.logsumexp(2)
        return (coarse.log_softmax(1)[:,:,None]+logits.log_softmax(2)).flatten(1).index_select(1,self.rev)
    def forward(self,x):
        b=bag(x,self.n,self.dec)
        base=self.prior+self.strength*torch.log1p((b@self.K)*10)
        if self.title: base=base+self.title*(F.normalize(b@self.text)@self.text.T)
        return self.decode(b,base)

def build(domain,family,trial,train):
    ml=domain=='ml100k'
    dec,sym,pop,title,strength=[
      (.92,.7,.6,0,2),(.99,1.,.4,0,5),(.85,.2,.8,3 if ml else 9,2),(.98,1.,.45,4 if ml else 14,4)
    ][trial-2]
    return Model(family,train,dec,sym,.55,pop,title,strength,1.4),.004,f"Normalized co-occurrence with decay {dec}, reverse {sym}, prior {pop}, title weight {title}, graph weight {strength} plus neural residual."
