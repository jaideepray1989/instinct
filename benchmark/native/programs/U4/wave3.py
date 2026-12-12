from wave2 import Graph,torch
class Adjust(Graph):
    def __init__(self,family,train,late=0.,tie=0.,**cfg):
        super().__init__(family,train,**cfg)
        x,y=train['x'],train['y']
        n=len(self.prior)
        if late:
            outgoing=torch.bincount(x[:,-1].clamp_min(0),minlength=n).float()
            incoming=torch.bincount(y,minlength=n).float()
            self.prior+=late*((incoming+3)/(outgoing+3)).log()
        if tie:
            _,idx,c=torch.unique(x,dim=0,return_inverse=True,return_counts=True)
            ix=idx.argsort()
            b=torch.zeros(n,n)
            for j in range(1,min(12,int(c.max()))):
                l,r=ix[:-j],ix[j:]
                m=(idx[l]==idx[r])&(x[l,-2]>=0)
                b.index_put_((y[l[m]],y[r[m]]),1./c[idx[l[m]]].float().sqrt(),accumulate=True)
            p=train['pop'].float()+1
            self.a+=tie*(b+b.T)/p[:,None]**.25/p**.4
def build(domain,family,trial,train):
    if domain=='ml100k':
        base=dict(k=8,decay=.72,rev=.3,src=.25,power=.4,scale=40.,pop=.35,title=3.,center=True)
        changes=[
         (dict(late=.7),'Weight targets by incoming vs outgoing frequency'),
         (dict(tie=30.),'Add co-target links from shared multi-item contexts'),
         (dict(context=.12,rev=.55,title=1.),'Reduce title effect and add prefix neighbors'),
         (dict(decay=.53,k=5,rev=.18,title=1.,scale=12.),'Emphasize close transitions with lower smoothing scale'),
         (dict(hop=2.,title=1.,decay=.68,rev=.15),'Diffuse short directed links over neighbors')]
    else:
        base=dict(k=16,decay=.89,rev=.85,net=.28,title=4.,pop=.6)
        changes=[
         (dict(late=.9),'Prioritize items frequently observed as targets over prefix items'),
         (dict(hop=4.,pop=.35),'Smooth sparse counts with two-hop mass'),
         (dict(power=.35,src=.35,scale=12.,title=2.,pop=.35),'Reduce popularity penalty and shrink rare links'),
         (dict(hop=1.5,title=3.,power=.42,src=.35,scale=25.,late=.6,pop=.4),'Combine two-hop mass with late-event prior'),
         (dict(title=6.,decay=.8,rev=1.,pop=.75,net=.18,recipe=2),'Increase content and popularity signals with dropout')]
    change,desc=changes[trial-11]
    return Adjust(family,train,**{**base,**change}),.01,desc
