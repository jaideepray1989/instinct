"""Bo's Discovery policy tests three representations and refines two of them.

Each family function takes the task slug (s), representation index (k) and
edit index (j). Its result contains model source and the hypothesis to test.
"""

import textwrap


def net(init, body):
    return (
        """import torch
from torch import nn
from torch.nn import functional as F
import math

class Model(nn.Module):
    def __init__(self):
        super().__init__()
"""
        + textwrap.indent(textwrap.dedent(init).strip(), "        ")
        + """

    def forward(self,x):
"""
        + textwrap.indent(textwrap.dedent(body).strip(), "        ")
        + """

def build(task):
    return Model()
"""
    )


def choose(h, larger):
    """Try all three representations, then revisit the best, runner-up and best."""
    step = len(h) - 2
    if step < 3:
        return step, step
    ranked = []
    for i, r in enumerate(h[2:5]):
        q = (r.get("validation") or {}).get("score")
        ranked.append(((1 if larger else -1) * q if q is not None else -1e9, i))
    ranked.sort(reverse=True)
    return ranked[[0, 1, 0][step - 3]][1], step


def joint(s, k, j):
    gr = s in (
        "comeback",
        "coupled-signals",
        "follow-through",
        "intent-blend",
        "organic-click",
        "price-fit",
        "return-window",
    )
    if gr:
        body = """g,a,s=x.split((8,8,4),-1)
d,r,e,p=s.unbind(-1)
t=torch.linspace(-1,1,x.size(1),device=x.device).expand_as(d)
same=(g*g[:,-1:]).sum(-1)
slot=(a*a[:,-1:]).sum(-1)
prev=F.pad(d[:,:-1],(1,0))
pr=F.pad(r[:,:-1],(1,0))
"""
        b = {
            "comeback": (
                "d,r,same,slot,(t==1).float()",
                "d,r,e,p,same,slot,t,(t==1).float(),same*d,same*r",
                "d,r,t,same,slot,d*same,r*same,e,p",
            ),
            "coupled-signals": (
                "d*r,d,r",
                "d*r,d,r,p,e,t",
                "d*r,(d-r).abs(),(d+r).abs(),d,r,e,p",
            ),
            "follow-through": (
                "prev,pr,d,r",
                "prev,pr,d,r,e,p,t,(t==-1).float()",
                "prev,pr,d,r,prev*d,prev*r,pr*d,pr*r,F.pad(e[:,:-1],(1,0)),F.pad(p[:,:-1],(1,0))",
            ),
            "intent-blend": ("d,r,e,p", "d,r,e,p,t", "d,r,t,d*r,e,p,d-e,p.abs()"),
            "organic-click": ("d,e,r", "d-e,d,r,t,p,e", "d,r,t,p,e,d*e,d-e"),
            "price-fit": (
                "d,r,p.abs()",
                "d,r,p.square(),p.abs(),e",
                "d,r,e,t,p,p.abs(),p.square(),p.abs()*d",
            ),
            "return-window": (
                "d,r,t",
                "d,r,e,p,t,t.square(),t**3",
                "d,r,e,p,t,(t*2).exp(),(t>0).float(),d*t",
            ),
        }[s][k]
        if s == "follow-through" and k == 2:
            b = "prev,pr,d,r,prev*d,prev*r,pr*d,pr*r,pe,pp"
            body += "pe=F.pad(e[:,:-1],(1,0))\npp=F.pad(p[:,:-1],(1,0))\n"
        features = b.split(",")
        m = 2 if s == "intent-blend" else 1
    else:
        body = """q,a=x.chunk(2,-1)
c=a-a.mean(1,keepdim=True)
u=q*a
v=a-q
p=v.abs()
h=(-v).relu()
mx=lambda z:z.amax(-1)
mn=lambda z:z.amin(-1)
sum4=lambda z:z.sum(-1)
l2=lambda z:z.square().sum(-1)
"""
        if s == "scarcity":
            body += "lead=a.topk(2,1).values\ngap=a-torch.where(a==lead[:,:1],lead[:,1:],lead[:,:1])\nshare=(a*2).softmax(1)\n"
        if s == "catalog-center":
            body += "dist=torch.cdist(a,a)\nnear=dist.sort(-1).values[...,1:]\n"
        b = {
            "catalog-center": (
                "-l2(c),sum4(a),sum4(u)",
                "-l2(c),-sum4(c.abs()),-near.mean(-1),-near.amin(-1),sum4(a),sum4(u)",
                "-near.mean(-1),-mx(near),-mn(near),-l2(c),-sum4(c.abs()),sum4(a)",
            ),
            "compatibility": (
                "sum4(u),sum4(a)",
                "sum4(u),sum4(a),l2(a)",
                "sum4(u),mx(u),mn(u),sum4(a)",
            ),
            "distinctiveness": (
                "l2(c),sum4(a)",
                "l2(c),sum4(a),sum4(u)",
                "l2(c),sum4(c.abs()),mx(c.abs()),sum4(u)",
            ),
            "scarcity": (
                "mx(gap),sum4(a),sum4(u)",
                "mx(gap.relu()),sum4(gap.relu()),sum4(a),mx(a),sum4(u)",
                "mx(share),sum4(share),mx(gap),sum4(a),sum4(gap.relu()),mx(c),sum4(u)",
            ),
            "specialist": (
                "mx(u),sum4(a),sum4(u)",
                "mx(u),sum4(u)",
                "mx(u),sum4(u),mn(u),sum4(a),sum4(u.relu())",
            ),
            "substitutes": (
                "-l2(v),sum4(a)",
                "-sum4(p),-l2(v),sum4(a),-mx(p)",
                "-l2(v),-sum4(p),sum4(a),sum4(u),-mx(p)",
            ),
            "veto": (
                "-mx(h),sum4(a),sum4(u)",
                "mn(v),sum4(a),-sum4(h),sum4(u)",
                "-mx(h),mn(v),sum4(a),-sum4(h),-l2(h),sum4(u)",
            ),
        }[s][k]
        features = b.split(",")
        if k == 2 and s not in ("specialist", "veto"):
            field = {
                "compatibility": "u",
                "distinctiveness": "c.square()",
                "substitutes": "p",
                "scarcity": "gap",
                "catalog-center": "c",
            }[s]
            features.extend([field + "[..., " + str(i) + "]" for i in range(4)])
        m = 1
    n = len(features)
    w = [32, 56, 48, 24, 80, 64][j]
    if k == 2 and not gr and s not in ("specialist", "veto"):
        n -= 0
    body += "z=torch.stack((" + ",".join(features) + "),-1)\n"
    if k != 2:
        body += "z=z-z.mean(1,keepdim=True)\n"
    act = ["nn.Identity()", "nn.SiLU()", "nn.GELU()"][k]
    init = f"""self.head=nn.Sequential(nn.Linear({n},{w},bias=False),{act},nn.Linear({w},{m},bias=False))
self.direct=nn.Linear({n},{m},bias=False)
nn.init.zeros_(self.direct.weight)"""
    if j >= 3:
        init += f"\nself.gate=nn.Linear({n},{m})"
        body += "score=self.head(z)*(1+0.3*self.gate(z).tanh())+6*self.direct(z)\n"
    else:
        body += "score=self.head(z)+8*self.direct(z)\n"
    if not gr:
        body += "return score.squeeze(-1)"
    else:
        body += "weight=score.softmax(1)\n"
        if m == 2:
            body += "joint=(g*weight[:,:,:1]).sum(1).unsqueeze(2)*(a*weight[:,:,1:]).sum(1).unsqueeze(1)\n"
        else:
            body += "joint=g.transpose(1,2)@(a*weight)\n"
        body += "return (joint.flatten(1)+1e-9).log().log_softmax(-1)"
    return (
        net(init, body),
        "a shared scorer with "
        + b
        + " and a linear skip for rapid learning of relative utility",
    )


def numeric(s, k, j):
    w = [8, 16, 24, 12, 32, 6][j]
    act = [
        "nn.Tanh()",
        "nn.SiLU()",
        "nn.GELU()",
        "nn.Tanh()",
        "nn.Softsign()",
        "nn.SiLU()",
    ][j]
    init = ""
    if s in (
        "consensus",
        "locality",
        "gradient",
        "peak-load",
        "range",
        "dispersion",
        "outlier-rejection",
    ):
        body = "u,v,a,r=x.unbind(-1)\n"
    else:
        body = "a,b=x.unbind(-1)\n"
    if s == "consensus":
        init = f"self.rates=nn.Parameter(torch.linspace(1.,3.,{w}))\nself.pool=nn.Parameter(torch.zeros({w}))\n"
        body += "scores=r.unsqueeze(-1)*self.rates\n"
        if k == 1:
            body += "scores=F.logsigmoid(scores)+r.unsqueeze(-1)\n"
        if k == 2:
            body += "scores=scores+0.1*scores.tanh()\n"
        body += "z=((scores.softmax(1)*a.unsqueeze(-1)).sum(1)*self.pool.softmax(0)).sum(1,True)\n"
    elif s == "locality":
        init = f"self.scale=nn.Parameter(torch.linspace(-2.,1.,{w}))\nself.fuse=nn.Parameter(torch.zeros({w}))\n"
        body += "dist=torch.cdist(x[:,:,:2],x[:,:,:2]).square()\ncount=(-dist.unsqueeze(-1)*self.scale.exp()).exp().sum(2)\n"
        body += ["count=count-1+1e-4\n", "", "count=(count-1+1e-4).sqrt()\n"][k]
        body += "z=((count*a.unsqueeze(-1)).sum(1)/count.sum(1)*self.fuse.softmax(0)).sum(1,True)\n"
    elif s == "outlier-rejection":
        init = f"self.scale=nn.Parameter(torch.linspace(1.,6.,{w}))\nself.fuse=nn.Parameter(torch.zeros({w}))\n"
        body += "a=a.sort(1).values\nr=torch.linspace(-1,1,a.size(1),device=x.device)[:,None]\n"
        body += [
            "q=(-r.square()*self.scale.square()).softmax(0)\n",
            "q=(-r.abs()*self.scale).softmax(0)\n",
            "q=(-r.square()*self.scale).softmax(0)\n",
        ][k]
        body += "z=((a@q)*self.fuse.softmax(0)).sum(1,True)\n"
    elif s == "delayed-response":
        n = [6, 10, 16][k]
        n2 = n if k != 2 else 2 * n
        body += f"""lags=torch.stack([(a[:,:-i]*b[:,i:]).mean(1) for i in range(1,{n + 1})],1)
"""
        if k == 2:
            body += f"lags=torch.cat((lags,torch.stack([(a[:,:-i]*b.diff(dim=1)[:,i-1:]).mean(1) for i in range(1,{n + 1})],1)),1)\n"
        return net(
            f"self.mix=nn.Sequential(nn.Linear({n2},{w * 3},bias=False),nn.Linear({w * 3},1,bias=False))",
            body + "return self.mix(lags)",
        ), "a bias-free lag bank with shared statistics over the valid overlap"
    elif s == "energy-decay":
        init = f"self.decay=nn.Parameter(torch.linspace(-3,-1.5,{w}))\nself.mix=nn.Parameter(torch.zeros({w}))\n"
        body += "age=torch.arange(a.size(1)-1,-1,-1,device=x.device)\nrate=(self.decay*2+2).exp()[:,None]\n"
        body += [
            "scores=-age*rate\n",
            "scores=-(age*rate)**1.25\n",
            "scores=-2*torch.log1p(age*rate)\n",
        ][k]
        body += "z=((a.square()@scores.softmax(1).T)*self.mix.softmax(0)).sum(1,True)\n"
    else:
        op = {
            "peak-load": "a.amax(1,True)",
            "range": "a.amax(1,True)-a.amin(1,True)",
            "gradient": "((u-u.mean(1,True))*(a-a.mean(1,True))).mean(1,True)",
            "dispersion": "a.std(1,correction=0,keepdim=True)",
            "cycle-extremes": "a.unfold(1,6,6).amax(-1).mean(1,True)",
            "running-record": "a.cummax(1).values.mean(1,True)",
            "shock": "a.diff(dim=1).amax(1,True)",
            "burst-count": "a.sign().diff(dim=1).abs().sum(1,True)/8",
            "resonance": 'torch.fft.rfft(a,norm="ortho").abs()[:,4:5]',
        }[s]
        body += "z=" + op + "\n"
    # Residual calibration around the physically natural measurement scale.
    if k == 0:
        init += f"self.cal=nn.Sequential(nn.Linear(1,{w}),{act},nn.Linear({w},1))"
        body += "return z+0.05*self.cal(z)"
    elif k == 1:
        init += f"self.cal=nn.Sequential(nn.Linear(2,{w},bias=False),{act},nn.Linear({w},1,bias=False))"
        body += "return z*(1+0.04*self.cal(torch.cat((z,z.square()),1)))"
    else:
        init += f"self.cal=nn.Sequential(nn.Linear(3,{w}),{act},nn.Linear({w},1))"
        body += "return z+0.1*self.cal(torch.cat((z,z.tanh(),z.abs()),1))"
    return net(init, body), "a compact residual calibration network on " + body.split(
        "z="
    )[-1].split("\n")[0] + " to limit estimation noise"


def panels(s, k, j):
    w = [32, 48, 64, 24, 80, 40][j]
    body = "a,b,c,d=x.chunk(4,1)\n"
    if s == "load-zone":
        init = f"self.expert=nn.Sequential(nn.Linear(12,{w},bias=False),nn.Linear({w},4,bias=False))\nself.gate=nn.Linear(4,4,bias=False)"
        body += [
            "weights=(20*a).softmax(1)\n",
            "weights=(20*(a+0.3*self.gate(a))).softmax(1)\n",
            "weights=(10*self.gate(a)).softmax(1)\n",
        ][k]
        if k == 0:
            init = init.split("\n")[0]
        body += "return (weights*self.expert(x[:,4:])).sum(1,True)"
        why = "sharp routing among linear response experts"
    if s == "normalized-load":
        init = f"self.offset=nn.Parameter(torch.linspace(-1.5,0.5,{w}))\nself.combine=nn.Sequential(nn.Linear({w},16,bias=False),nn.Linear(16,1,bias=False))"
        body += [
            "u,v=a.abs().mean(1,True),b.abs().mean(1,True)",
            "u,v=a.square().mean(1,True).sqrt(),b.square().mean(1,True).sqrt()",
            "u,v=a.abs().mean(1,True),b.square().mean(1,True)",
        ][k]
        body += "\nreturn self.combine(u/(self.offset.exp()+v))"
        why = "a learned mixture of capacity-normalized utilization channels"
    if s == "phase-lock":
        n = [4, 6, 8][k]
        init = f"self.mix=nn.Sequential(nn.Linear({n * 2},{w},bias=False),nn.Linear({w},1,bias=False))"
        body += f"phase=a.unsqueeze(2)*torch.arange(1,{n + 1},device=x.device)\nreturn self.mix(torch.cat((phase.sin(),phase.cos()),2).mean(1))"
        why = "tied Fourier modes with linear superposition across sensors"
    if s == "relative-order":
        init = f"self.cal=nn.Sequential(nn.Linear(1,{w}),nn.SiLU(),nn.Linear({w},1))"
        body += [
            "z=(a>b).float()",
            "z=(150*(a-b)).sigmoid()",
            "z=0.5+0.5*(250*(a-b)).tanh()",
        ][k]
        body += (
            "\n"
            + [
                "return (z.unsqueeze(2)+0.05*self.cal(z.unsqueeze(2))).mean(1)",
                "z=z.mean(1,True)\nreturn z+0.1*self.cal(z)",
                "z=z.mean(1,True)\nreturn z*(1+0.1*self.cal(z))",
            ][j % 3]
        )
        why = "shared calibration of directional comparison units"
    if s == "risk-band":
        n = [48, 80, 128, 56, 96, 64][j]
        init = f"""self.edge=nn.Parameter(torch.linspace(-2,2,{n}))
self.mix=nn.Sequential(nn.Linear({n - 1},{w},bias=False),nn.Linear({w},1,bias=False))"""
        body += f"""above=({[80, 180, 60][k]}*(x.unsqueeze(-1)-self.edge)).sigmoid()
bins=(above[:,:,:-1]-above[:,:,1:]).sum(1)
return self.mix(bins)"""
        why = "adaptive adjacent sigmoid differences modeling a bounded risk interval"
    if s == "panel-match":
        n = [6, 2, 6][k]
        init = f"self.mix=nn.Sequential(nn.Linear({n},{w},bias=False),nn.Linear({w},1,bias=False))"
        body += [
            "z=torch.stack((a*b,c*d,a*c,b*d,a*d,b*c),1)",
            "z=torch.stack((a*b,c*d),1)",
            "z=torch.stack((a*b,c*d,a*c,b*d,a*d,b*c),1)",
        ][k]
        if k == 2:
            init += "\nself.gain=nn.Parameter(torch.zeros(6,1))"
            body += "\nz=z*(1+self.gain)"
        body += "\nreturn self.mix(z.sum(2)/2)"
        why = "tying the panel cross terms to eliminate per-sensor drift"
    if s == "shared-response":
        init = f"self.proj=nn.Sequential(nn.Linear(10,{w},bias=False),nn.Linear({w},1,bias=False))"
        body += "z=torch.stack((a,b,c,d,a*b,c*d,a*c,b*d,a*d,b*c),2)\n"
        if k == 2:
            init += f"\nself.deep=nn.Sequential(nn.Linear(10,{w}),nn.SiLU(),nn.Linear({w},1))"
            body += "return (self.proj(z)+self.deep(z)).tanh().sum(1)/2"
        else:
            body += [
                "return self.proj(z).tanh().sum(1)/2",
                "return self.proj(z).sin().sum(1)/2",
            ][k]
        why = "a bounded shared nonlinear response after bilinear mixing"
    return net(init, body), why


def image(s, k, j):
    w = [24, 32, 20, 28, 36, 16][j]
    act = ["nn.GELU()", "nn.SiLU()", "nn.ReLU()"][k]
    init = ""
    body = ""
    out = 1
    if s == "contrast":
        init = f"self.cal=nn.Sequential(nn.Conv2d(2,{w},1),{act},nn.Conv2d({w},1,1))"
        body = """v=x.flatten(1).sort(1).values
gaps=v.diff(dim=1)
step=torch.where(gaps>1e-5,gaps,torch.ones_like(gaps)*10).amin(1)
offset=x-x.amin((2,3),True)
stretch=offset/offset.amax((2,3),True).clamp_min(1e-5)
z=offset/(16*step[:,None,None,None])
"""
        body += ["context=stretch", "context=z.square()", "context=x"][k]
        body += "\nreturn (z+0.01*self.cal(torch.cat((z,context),1))).flatten(1)"
        return (
            net(init, body),
            "a learned calibration of quantization-step normalization to preserve scans without full contrast",
        )
    if s == "horizontal-blur":
        # A binomial prior suppresses the Nyquist band. Learn missing detail
        # from physical feasibility, scan margins and local structure.
        body = """freq=torch.arange(5,device=x.device)
response=(1+torch.cos(math.pi*freq/4))/2
blur_inverse=torch.where(response>1e-4,1/response,torch.zeros_like(response))
base=torch.fft.irfft(torch.fft.rfft(x)*blur_inverse)
alt=(1-2*(torch.arange(8,device=x.device)%2)).to(x.dtype)
lo=torch.maximum(-base[...,::2].amin(3,True),base[...,1::2].amax(3,True)-1)
hi=torch.minimum(1-base[...,::2].amax(3,True),base[...,1::2].amin(3,True))
mid=(lo+hi)/2
edge=(base[...,-1:]-base[...,:1])/2
"""
        body += [
            "guide=mid",
            "guide=edge.minimum(hi).maximum(lo)",
            "guide=(mid+edge)*0.5",
        ][k]
        body += "\ny=base+alt*guide\nz=torch.cat((x,y,base,alt.expand_as(x)),1)\n"
        n = 4
        tail = "return (y+alt*(alt*self.cnn(z)).mean(3,True)).flatten(1)"
        why = "a learned alternating-row correction to a periodic binomial inverse"
    if s == "line-art":
        init = f"""self.read=nn.Sequential(nn.Conv2d(64,{w},1),{act},nn.Conv2d({w},1,1),nn.Sigmoid())"""
        body = f"""neigh=F.unfold(x,3,padding=1).reshape(x.size(0),9,8,8)
cross=neigh[:,[1,3,5,7]].amin(1,True)
square=neigh.amin(1,True)
levels=(torch.arange(16,device=x.device)+0.5)/16
planes=(torch.cat((x,cross,square,(x-cross).relu()),1).unsqueeze(2)-levels.view(1,1,16,1,1))
return self.read({[3, 5, 8][k]}*(planes*{[180, 300, 110][k]}).sigmoid().flatten(1,2)).flatten(1)"""
        return net(
            init, body
        ), "high-slope morphological threshold channels with a shared pixel classifier"
    if s == "multiple-exposure":
        init = "self.weight=nn.Parameter(torch.zeros(1,3,1,1))\n"
        body = "y=(x*(self.weight*10).softmax(1)).sum(1,True)\nz=torch.cat((y,2*y-1,(y-.5).abs(),x-y),1)\n"
        n = 6
        tail = "return (y+self.cnn(z)).clamp(-0.02,1.02).flatten(1)"
        why = "noise-adaptive fusion with centered intensity channels"
    if s == "salt":
        body = """mask=((x==0)|(x==1)).float()
z=torch.cat((x,mask,1-mask,(x-.5)*mask,x*(1-mask)),1)
"""
        n = 5
        tail = "return (x+mask*self.cnn(z)).clamp(-.02,1.02).flatten(1)"
        why = "separate reliable context and extreme-value pathways"
    if s == "occluded":
        n = 3
        body = """y,m=x.chunk(2,1)
z=torch.cat((y,m,1-m),1)
"""
        tail = "return (m*y+(1-m)*self.cnn(z).sigmoid()).flatten(1)"
        why = "explicit complementary mask channels with local and global context"
    if s == "upsample":
        n = 4
        out = 4
        body = """y=F.avg_pool2d(x,2)
z=torch.cat((y,y.square(),(y-.5).abs(),(2*y-1)),1)
"""
        tail = """u=self.cnn(z)
u=x+F.pixel_shuffle(u-u.mean(1,True),2)
return u.clamp(-.01,1.01).flatten(1)"""
        why = "learned phase-specific residuals with a conservation constraint"
    if s == "interlace":
        n = 4
        body = """y=x[:,:,::2]
nextrow=F.pad(y[:,:,1:],(0,0,0,1),mode='replicate')
guide=(y+nextrow)/2
z=torch.cat((y,nextrow,guide,(y-nextrow).abs()),1)
"""
        tail = (
            "return torch.stack((y,(guide+self.cnn(z)).clamp(-.02,1.02)),3).flatten(1)"
        )
        why = "a row-pair residual interpolator with explicit edge magnitude"
    if k != 1:
        body += "h=torch.linspace(-1,1,z.size(2),device=x.device)[None,None,:,None].expand_as(z[:,:1])\nv=torch.linspace(-1,1,z.size(3),device=x.device)[None,None,None,:].expand_as(h)\nz=torch.cat((z,h,v),1)\n"
        n += 2
    if k == 2 or j >= 3:
        pixels = 16 if s == "upsample" else 32 if s == "interlace" else 64
        init += f"self.global_path=nn.Sequential(nn.Flatten(),nn.Linear({pixels * n},96),nn.GELU(),nn.Linear(96,{pixels * out}))\n"
        tail = tail.replace(
            "self.cnn(z)",
            "(self.cnn(z)+self.global_path(z).view(z.size(0),-1,z.size(2),z.size(3)))",
        )
    d = [2, 3, 2, 3, 2, 4][j]
    init += (
        f"self.cnn=nn.Sequential(nn.Conv2d({n},{w},3,padding=1),{act},"
        + f"nn.Conv2d({w},{w},3,padding=1),{act}," * d
        + f"nn.Conv2d({w},{out},3,padding=1))"
    )
    return net(init, body + tail), why


def language(s, k, j):
    w = [24, 32, 16, 28, 36, 20][j]
    boundary = {"letter-case": 12, "list-boundary": 18, "literal-style": 0}.get(s, 24)
    extra = boundary in (12, 18)
    byte_dim = [8, 14, 6][k]
    # Character type groups give dense evidence even on scarce prefixes.
    init = f"""self.emb=nn.Embedding(129,{byte_dim})
u=torch.arange(129)
kinds=[(u>=97)&(u<=122),(u>=65)&(u<=90),(u>=48)&(u<=57)]
kinds.extend(u==v for v in (32,10,95,46,44,58,39,34,40,41,91,93,123,125,61,45,35,96,43))
self.register_buffer('syntax',torch.stack(kinds,1).float())
"""
    n = 22 + byte_dim
    dropout = [0.25, 0.15, 0.35, 0.2, 0.3, 0.1][j]
    nlocal = 3 if k == 0 else 4
    sides = 2 if extra else 1
    dim = sides * (n * (nlocal + 2) + 2 * 22 + 4 + w * 2) + 3
    init += f"""self.conv=nn.Sequential(nn.Conv1d({n},{w},3,padding=1),nn.GELU(),nn.Conv1d({w},{w},3,padding=1),nn.GELU())
self.head=nn.Sequential(nn.Linear({dim},{w * 2}),nn.GELU(),nn.Dropout({dropout}),nn.Linear({w * 2},2))
self.drop=nn.Dropout({dropout})"""
    parts = (
        f"[x[:,:{boundary}].flip(1),x[:,{boundary}:]]"
        if extra
        else "[x]"
        if boundary == 0
        else "[x.flip(1)]"
    )
    body = f"""pieces=[]
for side in {parts}:
    tags=self.syntax[side]
    z=torch.cat((self.drop(self.emb(side))*{[0.4, 0.65, 0.25][k]},tags*2),2)
    local=self.conv(z.transpose(1,2)).transpose(1,2)
    word=tags[:,:,:3].sum(2)+tags[:,:,5]
    blank=tags[:,:,3]+tags[:,:,4]
    run=word.cumprod(1)
    n=run.sum(1,True)
    spaces=blank.cumprod(1).sum(1,True)
    width=(1-tags[:,:,4]).cumprod(1).sum(1,True)
    boundary=z.gather(1,n.long().clamp_max(side.size(1)-1).unsqueeze(2).expand(-1,-1,z.size(2))).squeeze(1)
    nextbyte=z.gather(1,spaces.long().clamp_max(side.size(1)-1).unsqueeze(2).expand(-1,-1,z.size(2))).squeeze(1)
    quotes=tags[:,:,9:11].sum(2)
    first=quotes/(quotes.cumsum(1).clamp_min(1)**2)
    name=(z*run.unsqueeze(2)).sum(1)/n.clamp_min(1)
    pooled=(local*first.unsqueeze(2)).sum(1) if {s == "literal-style"} else local.mean(1)
    counts=tags.sum(1)
    pieces.extend([z[:,:{nlocal}].flatten(1),boundary,{"nextbyte" if extra or s == "line-wrap" else "name"},counts.sqrt(),tags[:,:6].sum(1).sqrt(),n/4,spaces/4,width/12,first.sum(1,True),pooled,local[:,0]])
counts=self.syntax[x].sum(1)
pieces.append(counts[:,11:17:2]-counts[:,12:17:2])
return self.head(torch.cat(pieces,1))"""
    return (
        net(init, body),
        "shared byte-shape and convolutional spelling pathways aligned to the missing symbol with dropout for rare contexts",
    )


def propose(p, t, h):
    """Return model source and a hypothesis for the next Discovery trial."""
    k, j = choose(h, t["metric"] == "ndcg@10")
    f = t["family"]
    make = {
        "vision": image,
        "dnn": joint,
        "gr": joint,
        "temporal": numeric,
        "sets": numeric,
        "slm": language,
        "tabular": panels,
    }[f]
    source, why = make(t["slug"], k, j)
    return (
        source,
        f"Test {why} on {t['slug']}. Reject this variant if mean validation {t['metric']} fails to improve on the supplied incumbent.",
    )
