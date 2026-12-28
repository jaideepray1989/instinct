"""Ada's Discovery policy varies the order of six candidate architectures.

Each family function takes the task slug (s) and variant index (i). Its result
contains standalone model source and the mechanism that variant tests.
"""

from textwrap import dedent, indent


def src(init, forward):
    return (
        """import torch
from torch import nn
from torch.nn import functional as F
import math

class Model(nn.Module):
    def __init__(self):
        super().__init__()
"""
        + indent(dedent(init).strip(), "        ")
        + "\n\n    def forward(self, x):\n"
        + indent(dedent(forward).strip(), "        ")
        + """

def build(task):
    return Model()
"""
    )


def dnn(s, i):
    why = {
        "catalog-center": "A representative slate item should be central in the coordinate system of the alternatives. Exchangeable axes remove nuisance degrees of freedom.",
        "compatibility": "Transfer the signed interaction across all four attributes. A common slope avoids spurious differences in importance.",
        "distinctiveness": "Translation-invariant distances measure local surprise. Pool axes before learning to discourage preference for particular coordinates.",
        "substitutes": "Calibrate distance rather than signed error, sharing the penalty across attributes.",
        "specialist": "Concentrating weight on the leading preference match prevents mediocre matches from obscuring a specialist.",
        "scarcity": "The lead over other candidates matters jointly with baseline quality. Shared competition statistics are independent of axis order.",
        "veto": "A weakest-link margin should explain rejection, with pooled quality breaking close calls.",
    }[s]
    # A set of symmetric marginals, ordered from simplest to richer.
    libs = {
        "catalog-center": (
            "squared length manhattan median_l1 medoid farthest",
            [
                "squared",
                "length",
                "manhattan",
                "squared medoid",
                "squared manhattan median_l1",
                "squared length medoid farthest",
            ],
        ),
        "compatibility": (
            "dot lead minimum",
            ["dot", "dot", "dot", "dot lead", "dot minimum", "dot lead minimum"],
        ),
        "distinctiveness": (
            "squared length manhattan medoid farthest",
            [
                "squared",
                "length",
                "manhattan",
                "squared length",
                "squared manhattan",
                "squared medoid farthest",
            ],
        ),
        "substitutes": (
            "squared length manhattan worst quality",
            [
                "squared",
                "manhattan",
                "length",
                "squared manhattan",
                "squared worst quality",
                "manhattan squared worst",
            ],
        ),
        "specialist": (
            "lead dot second",
            [
                "lead",
                "lead dot",
                "lead second",
                "lead dot second",
                "lead dot",
                "lead second dot",
            ],
        ),
        "scarcity": (
            "gap sumgap quality height share strongest",
            [
                "gap quality",
                "sumgap quality",
                "gap quality height",
                "share quality",
                "gap sumgap quality",
                "gap quality strongest sumgap",
            ],
        ),
        "veto": (
            "weak violation quality total secondweak",
            [
                "weak",
                "weak quality",
                "violation quality",
                "weak total",
                "weak quality secondweak",
                "weak violation total quality",
            ],
        ),
    }
    defs = {
        "squared": "delta.square().sum(-1)",
        "length": "delta.norm(dim=-1)",
        "manhattan": "delta.sum(-1)",
        "median_l1": "(a-a.median(1,keepdim=True).values).abs().sum(-1)",
        "medoid": "torch.cdist(a,a).mean(2)",
        "farthest": "torch.cdist(a,a).amax(2)",
        "dot": "p.sum(-1)",
        "lead": "p.amax(-1)",
        "minimum": "p.amin(-1)",
        "second": "p.topk(2,-1).values[...,1]",
        "worst": "delta.amax(-1)",
        "quality": "a.mean(-1)",
        "gap": "g.amax(-1)",
        "sumgap": "g.relu().sum(-1)",
        "height": "a.amax(-1)",
        "share": "(a*2).softmax(1).amax(-1)",
        "strongest": "g.clamp_max(0).amax(-1)",
        "weak": "m.amin(-1)",
        "violation": "-(-m).relu().amax(-1)",
        "total": "-(-m).relu().sum(-1)",
        "secondweak": "m.topk(2,-1,largest=False).values[...,1]",
    }
    fields = libs[s][1][i].split()
    init = ""
    pre = "q,a=x.chunk(2,-1)\n"
    if s in ("catalog-center", "distinctiveness"):
        pre += "delta=(a-a.mean(1,keepdim=True)).abs()\n"
    if s in ("compatibility", "specialist"):
        pre += "p=q*a\n"
    if s == "substitutes":
        pre += "delta=(a-q).abs()\n"
    if s == "scarcity":
        pre += "best=a.topk(2,dim=1).values\ng=a-torch.where(a==best[:,:1],best[:,1:],best[:,:1])\n"
    if s == "veto":
        pre += "m=a-q\n"
    if i == 1 and s == "compatibility":
        return src(
            "self.match=nn.Sequential(nn.Linear(1,32,bias=False),nn.Tanh(),nn.Linear(32,1,bias=False))",
            pre + "return self.match(p.unsqueeze(-1)).sum(-2).squeeze(-1)",
        ), why + " Test a monotone saturating response per coordinate."
    if i == 2 and s == "compatibility":
        return src(
            "self.value=nn.Sequential(nn.Linear(2,32),nn.GELU(),nn.Linear(32,1,bias=False))",
            pre + "return self.value(torch.stack((p,p.abs()),-1)).sum(-2).squeeze(-1)",
        ), why + " Allow distinct curvatures for positive and negative matches."
    n = len(fields)
    pre += (
        "z=torch.stack(("
        + ",".join(defs[a] for a in fields)
        + ",),-1)\nz=z-z.mean(1,keepdim=True)\n"
    )
    if i in (0, 1, 3):
        init = f"self.scorer=nn.Sequential(nn.Linear({n},48,bias=False),nn.Linear(48,1,bias=False))"
        method = "a factorized linear score"
    elif i in (2, 4):
        init = f"self.scorer=nn.Sequential(nn.Linear({n},48),nn.SiLU(),nn.Linear(48,1,bias=False))"
        method = "a smooth nonlinear calibration"
    else:
        init = f"self.scorer=nn.Sequential(nn.Linear({n},32),nn.ReLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,1,bias=False))"
        method = "a two-stage scorer"
    return src(
        init, pre + "return (2*self.scorer(z)).squeeze(-1)"
    ), why + " Test " + method + " of " + ", ".join(fields) + "."


def gr(s, i):
    # Keep event selection separate from projection into catalog coordinates.
    pre = """g,v,r=x.split((8,8,4),dim=-1)
d,sat,e,p=r.unbind(-1)
t=torch.linspace(-1,1,x.size(1),device=x.device,dtype=x.dtype).expand_as(d)
match=(g*g[:,-1:]).sum(-1)
variant=(v*v[:,-1:]).sum(-1)
"""
    reason = {
        "intent-blend": "Allow the slot and group decoders to attend to distinct visits, with no dependence on arbitrary catalog numbers.",
        "organic-click": "Correct dwell for exposure using an eventwise score before forming item probabilities.",
        "coupled-signals": "Give agreement between dwell and satisfaction its own signed interaction channel.",
        "comeback": "Match past events to the group of the newest one while allowing the current event a separate penalty.",
        "follow-through": "Align the source engagement with the following item. Eliminate nuisance features from the transition network.",
        "price-fit": "Supply centered price magnitude to a dwell scorer to separate attractiveness from affordability.",
        "return-window": "Favor a smooth recency gradient and keep satisfaction attached to the item it describes.",
    }[s]
    forms = {
        "organic-click": [
            "d,sat,e",
            "d-e,sat",
            "d,sat,e",
            "d-e,sat,e",
            "d,sat,e",
            "d,sat,e,t",
        ],
        "coupled-signals": [
            "d*sat,d,sat",
            "d*sat,d",
            "d*sat,d,sat",
            "d*sat,d+sat",
            "d*sat,d,sat",
            "d*sat,d,sat,d.abs(),sat.abs()",
        ],
        "intent-blend": ["d,sat", "d,sat", "d,sat", "d,sat,d*sat", "d,sat", "d,sat,t"],
        "comeback": [
            "d,match,(t==1).float()",
            "d,match,variant,(t==1).float()",
            "d,match,variant,(t==1).float()",
            "d,match,t",
            "d,match,(t==1).float()",
            "d,sat,match,variant,(t==1).float(),t",
        ],
        "follow-through": [
            "before,sat",
            "before,sat,d",
            "before,sat",
            "before,sat,before*sat",
            "before,sat",
            "before,sat,d,before*sat",
        ],
        "price-fit": [
            "d,p.abs()",
            "d,p.square()",
            "d,p.abs(),p.square()",
            "d,p.abs(),p.square()",
            "d,p.abs()",
            "d,p.abs(),p.square(),sat",
        ],
        "return-window": [
            "sat,t",
            "sat,t,t.square()",
            "sat,t",
            "sat,t,t*sat",
            "sat,t",
            "sat,t,t.square(),t.pow(3)",
        ],
    }
    if s == "follow-through":
        pre += "before=d[:,:-1]\nd,sat=d[:,1:],sat[:,1:]\ng,v=g[:,1:],v[:,1:]\n"
    features = forms[s][i]
    n = features.count(",") + 1
    o = 2 if s == "intent-blend" else 1
    mid = ["", "", "nn.SiLU(),", "", "", "nn.GELU(),nn.Linear(48,48),nn.SiLU(),"][i]
    init = f"self.route=nn.Sequential(nn.Linear({n},48,bias=False),{mid}nn.Linear(48,{o},bias=False))"
    if i in (0, 2, 4, 5):
        init += "\nself.noise=nn.Parameter(torch.tensor(-3.0))"
    pre += f"z=torch.stack(({features}),-1)\nlogits=2*self.route(z)\n"
    if s == "intent-blend":
        pre += """w=logits.softmax(1)
group=(g*w[...,:1]).sum(1)
slot=(v*w[...,1:]).sum(1)
joint=group[:,:,None]*slot[:,None,:]
"""
    else:
        pre += "joint=g.transpose(1,2)@(v*logits.softmax(1))\n"
    if i == 4:
        # Probability of a revisit is sometimes driven by the best single event.
        if o == 1:
            pre += "joint=(g.unsqueeze(-1)*v.unsqueeze(-2)*logits.softmax(1).unsqueeze(-1)).amax(1)\n"
        else:
            pre += "group=(g*w[...,:1]).amax(1)\nslot=(v*w[...,1:]).amax(1)\njoint=group[:,:,None]*slot[:,None,:]\n"
        pre += "joint=joint/joint.sum((1,2),keepdim=True).clamp_min(1e-12)\n"
    if i in (0, 2, 4, 5):
        pre += "joint=joint.lerp(torch.ones_like(joint)/64,self.noise.sigmoid())\n"
    elif i == 3:
        pre += "joint=joint.pow(1.5)\n"
    pre += "return (joint.flatten(1)+1e-10).log().log_softmax(-1)"
    mech = [
        "Use a linear embedding with a learned catalog background.",
        "Use reduced attention features and pure event mass.",
        "Test nonlinear calibration with a uniform exploration component.",
        "Sharpen probabilities after duplicate pooling.",
        "Pool by the strongest repeat instead of the sum.",
        "Test conditional weighting with a deeper interaction layer.",
    ][i]
    return src(init, pre), reason + " " + mech


def calibration(i):
    # A near-identity residual MLP in sensor units, optionally constrained to
    # preserve origins, odd symmetry, local smoothness, or positive homogeneity.
    op = ["nn.Tanh()", "nn.SiLU()", "nn.ReLU()", "nn.Tanh()", "nn.SiLU()", "nn.GELU()"][
        i
    ]
    bias = i not in (0, 2, 3)
    init = f"""self.map=nn.Sequential(nn.Linear(1,16,bias={bias}),{op},nn.Linear(16,1,bias={bias}))
nn.init.zeros_(self.map[-1].weight)
"""
    if bias:
        init += "nn.init.zeros_(self.map[-1].bias)\n"
    if i == 3:
        init += "self.gain=nn.Parameter(torch.ones(()))\n"
        p = "self.gain*u + 0.1*self.map(u)"
    elif i == 4:
        p = "u + 0.05*(self.map(u)-self.map(-u))"
    elif i == 5:
        p = "u * (1 + 0.1*self.map(u.abs()))"
    else:
        p = ["u+0.1*self.map(u)", "u+0.2*self.map(u)", "u+0.1*self.map(u)"][i]
    return (
        init,
        "z=" + p + "\n",
        [
            "odd residual",
            "smooth affine residual",
            "piecewise homogeneous",
            "gain and saturation",
            "antisymmetric",
            "multiplicative",
        ][i],
    )


def sets(s, i):
    init, cal, name = calibration(i)
    pre = "v=x[...,2:3]\n"
    why = {
        "peak-load": "Preserve instantaneous maxima. An initially neutral sensor response should avoid downward shrinkage at large values.",
        "range": "Differencing two pooled extrema preserves translation symmetry without representing the origin.",
        "dispersion": "Estimate scale from the centered second moment, avoiding sensitivity to shifts or array length.",
        "gradient": "A horizontal reversal should reverse the sign of local covariance. Separate the product of means from local association.",
    }
    if s in ("peak-load", "range", "dispersion"):
        if s == "peak-load":
            pre += "u=v\n"
            pool = "z.amax(1)"
        if s == "range":
            pre += "u=v-v.mean(1,keepdim=True)\n"
            pool = "z.amax(1)-z.amin(1)"
        if s == "dispersion":
            pre += "u=v-v.mean(1,keepdim=True)\n"
            pool = "(z.square().mean(1)+1e-9).sqrt()"
        if i == 3 and s == "dispersion":
            pre += "u=u.abs()\n"
        return src(init, pre + cal + "return " + pool), why[
            s
        ] + " Test " + name + " calibration before pooling."
    if s == "gradient":
        pre += "a=x[...,:1]\naa=a.mean(1,keepdim=True)\nbb=v.mean(1,keepdim=True)\n"
        if i in (0, 2, 4):
            pre += "u=(a-aa)*(v-bb)\n"
        else:
            pre += "u=a*v\n"
        if i in (2, 5):
            pre += cal + "return z.mean(1)"
        else:
            init += "self.shift=nn.Sequential(nn.Linear(1,16,bias=False),nn.Linear(16,1,bias=False))\n"
            pre += cal + "return z.mean(1)+self.shift((aa*bb).squeeze(1))"
        return src(init, pre), why[
            s
        ] + " Test " + name + " calibration of the products."
    if s == "outlier-rejection":
        init, _, name = calibration(i)
        pre += """n=x.size(1)
a=v.sort(1).values
u=(a[:,(n-1)//2]+a[:,n//2])*.5
"""
        if i < 3:
            return (
                src(init, pre + cal + "return z"),
                "Median aggregation gives a bounded influence estimate with "
                + name
                + " calibration.",
            )
        init += "self.scale=nn.Parameter(torch.linspace(0.5,4.,8))\nself.mix=nn.Linear(8,1,bias=False)\nnn.init.zeros_(self.mix.weight)\n"
        if i == 3:
            pre += "d=(torch.arange(n,device=x.device,dtype=x.dtype)-(n-1)/2.).reshape(1,n,1)\n"
        else:
            pre += "d=v-u[:,None,:]\n"
        if i == 5:
            pre += "d=d/d.abs().median(1,keepdim=True).values.clamp_min(.1)\n"
        vals = "a" if i == 3 else "v"
        pre += (
            cal
            + f"w=(-d.square()*self.scale.exp()).softmax(1)\nreturn z+self.mix((w*({vals}-u[:,None,:])).sum(1))"
        )
        return src(init, pre), "Use " + ["rank", "measurement", "relative"][
            i - 3
        ] + " deviations from the median to learn bounded residuals."
    if s == "consensus":
        # Learn how confidence translates to comparability between any two reports.
        if i in (0, 1, 2):
            init = "self.log_gain=nn.Parameter(torch.linspace(-1,1,16))\nself.combine=nn.Linear(16,1,bias=False)\nnn.init.constant_(self.combine.weight,1/16)"
            pre += "c=x[...,3:4]*self.log_gain.exp()\n"
            if i == 1:
                init += "\nself.curve=nn.Sequential(nn.Linear(1,16),nn.SiLU(),nn.Linear(16,16))"
                pre += "c=c+self.curve(x[...,3:4])\n"
            if i == 2:
                init += "\nself.offset=nn.Parameter(torch.linspace(-2,2,16))"
                pre += "c=F.logsigmoid(c+self.offset)\n"
            pre += "return self.combine((c.softmax(1)*v).sum(1))"
        else:
            init = "self.net=nn.Sequential(nn.Linear(1,32),nn.SiLU(),nn.Linear(32,1))"
            fn = ["c", "c-c.mean(1,keepdim=True)", "c-c.amax(1,keepdim=True)"][i - 3]
            pre += f"c=x[...,3:4]\nd={fn}\nreturn ((c+self.net(d)).softmax(1)*v).sum(1)"
        return src(init, pre), "Weight readings with " + [
            "multiple temperatures",
            "temperature-specific corrections",
            "saturating gates",
            "an absolute logit calibration",
            "a centered calibration",
            "a best-relative calibration",
        ][i] + " to retain confidence without learning location biases."
    if s == "locality":
        pre += """a=x[...,:2]
d=(a[:,:,None]-a[:,None,:]).square().sum(-1,keepdim=True)
"""
        init = "self.log_precision=nn.Parameter(torch.linspace(-1.,3.,16))\nself.mix=nn.Linear(16,1,bias=False)\nnn.init.constant_(self.mix.weight,1/16)\n"
        pre += "kernel=torch.exp(-d*self.log_precision.exp())\n"
        if i in (1, 2, 4):
            pre += "kernel=kernel*(1-torch.eye(x.size(1),device=x.device,dtype=x.dtype)[:,:,None])\n"
        pre += "count=kernel.sum(2)\n"
        if i in (0, 1):
            pre += "score=(count+1e-5).log()\n"
        elif i in (2, 3):
            init += "self.sharp=nn.Parameter(torch.ones(16))\n"
            pre += "score=count*self.sharp\n"
        else:
            init += (
                "self.gate=nn.Sequential(nn.Linear(16,24),nn.SiLU(),nn.Linear(24,16))\n"
            )
            pre += "score=count.log1p()+self.gate(count.log1p())\n"
        pre += "return self.mix((score.softmax(1)*v).sum(1))"
        return src(init, pre), "Estimate spatial support by " + [
            "inclusive",
            "exclusive",
            "exponentiated exclusive",
            "exponentiated inclusive",
            "nonlinear exclusive",
            "nonlinear inclusive",
        ][i] + " radial pooling. Dense groups should carry more weight."


def temporal(s, i):
    init, cal, name = calibration(i)
    pre = "a=x[...,:1]\n"
    if s in ("shock", "cycle-extremes", "running-record", "resonance", "burst-count"):
        what = {
            "shock": "Positive differences remove baseline shifts while preserving upward transients.",
            "running-record": "Cumulative maxima retain duration and preserve the onset of a record.",
            "cycle-extremes": "Peak reads are comparable across cycles, so share calibration between all four and average after pooling.",
            "resonance": "A complex quadrature pair at the specified period gives a phase-invariant amplitude.",
            "burst-count": "Local sign contrasts suppress amplitude before aggregation, preserving tiny crossings.",
        }
        if s == "shock":
            pre += "u=a.diff(dim=1)\n"
            pool = "z.amax(1)"
        elif s == "cycle-extremes":
            pre += "u=a\n"
            pool = "z.reshape(-1,4,6,1).amax(2).mean(1)"
        elif s == "running-record":
            pre += "u=a\n"
            pool = "z.cummax(1).values.mean(1)"
        elif s == "resonance":
            if i < 3:
                pre += 'u=torch.fft.rfft(a,dim=1,norm="ortho").abs()[:,a.size(1)//6]\n'
                pool = "z"
            else:
                pre += "u=a\n"
                pool = 'torch.fft.rfft(z,dim=1,norm="ortho").abs()[:,z.size(1)//6]'
        elif s == "burst-count":
            if i in (1, 3, 4):
                pre += "u=a.sign()\n"
                pool = "z.diff(dim=1).abs().sum(1)/12"
            elif i == 5:
                pre += "u=(a[:,1:].sign()*a[:,:-1].sign())\n"
                pool = "(1-z).sum(1)/12"
            else:
                pre += "u=a.sign().diff(dim=1).abs()/2\n"
                pool = "z.sum(1)/6"
        return src(init, pre + cal + "return " + pool), what[
            s
        ] + " Try " + name + " sensor calibration."
    if s == "energy-decay":
        if i == 0:
            init = "self.rate=nn.Sequential(nn.Linear(1,16,bias=False),nn.Linear(16,1,bias=False))"
            pre += "age=torch.arange(a.size(1)-1,-1,-1,device=x.device,dtype=x.dtype)[:,None]\nrate=self.rate(torch.ones_like(age[:1])).sigmoid()\nreturn (a.square()*(-age*rate).softmax(0)).sum(1)"
        elif i in (1, 2, 3):
            init = "self.log_rate=nn.Parameter(torch.linspace(-5.,0.,16))\nself.read=nn.Linear(16,1,bias=False)\nnn.init.constant_(self.read.weight,1/16)\n"
            pre += "age=torch.arange(a.size(1)-1,-1,-1,device=x.device,dtype=x.dtype)[:,None]\nw=(-age*self.log_rate.exp()).softmax(0)\n"
            if i == 2:
                pre += (
                    "return (a.squeeze(-1).square()@w@self.read.weight.softmax(1).t())"
                )
            elif i == 3:
                init += "self.shape=nn.Sequential(nn.Linear(1,8),nn.SiLU(),nn.Linear(8,1))\n"
                pre += "return self.read((a.square()*(1+.1*self.shape(a.abs()))).squeeze(-1)@w)"
            else:
                pre += "return self.read(a.squeeze(-1).square()@w)"
        else:
            init = "self.clock=nn.Sequential(nn.Linear(1,24),nn.Tanh(),nn.Linear(24,1))"
            pre += "age=torch.linspace(0.,1.,a.size(1),device=x.device,dtype=x.dtype)[:,None]\nw=self.clock(age)\n"
            if i == 5:
                pre += "w=w.sigmoid().cumsum(0)\n"
            else:
                pre += "w=4*w\n"
            pre += "return (a.square()*w.softmax(0)).sum(1)"
        return src(init, pre), "Use " + [
            "a learned positive decay",
            "several decay scales",
            "a convex decay mixture",
            "amplitude-adjusted decay",
            "a shared time network",
            "monotone clock increments",
        ][i] + " to downweight older squared readings."
    if s == "delayed-response":
        lags = [6, 8, 12, 6, 8, 12][i]
        pre += f"""v=x[:,:,1]
source=F.pad(a.squeeze(-1)[:,:-1],({lags},0)).unfold(1,{lags},1).flip(-1)
lags=torch.arange(1,{lags + 1},device=x.device)
c=(source*v[:,:,None]).sum(1)/(a.size(1)-lags)
"""
        if i in (0, 1, 2):
            init = f"self.delay=nn.Sequential(nn.Linear({lags},12,bias=False),nn.Linear(12,1,bias=False))"
            if i == 1:
                init = f"self.delay=nn.Sequential(nn.Linear({lags},16,bias=False),nn.Tanh(),nn.Linear(16,1,bias=False))"
            pre += "return self.delay(c)"
        else:
            init = f"self.score=nn.Sequential(nn.Linear({lags},16),nn.SiLU(),nn.Linear(16,{lags}))\nself.delay=nn.Parameter(torch.zeros({lags}))"
            if i == 3:
                pre += "w=(8*self.delay+self.score(torch.ones_like(c))).softmax(1)\n"
            elif i == 4:
                pre += "w=(8*self.delay+self.score(c)).softmax(1)\n"
            else:
                pre += "w=(8*self.delay+self.score(c.abs())).softmax(1)\n"
            pre += "return (c*w).sum(1,keepdim=True)"
        return src(
            init, pre
        ), "Compare causal lag products with overlap correction and " + [
            "a linear projection",
            "a bounded projection",
            "a longer history projection",
            "shared attention across delays",
            "signal-conditioned lag weighting",
            "magnitude-conditioned lag weighting",
        ][i] + "."


def tabular(s, i):
    pre = "a,b,c,d=x.reshape(-1,4,4).unbind(1)\n"
    if s == "load-zone":
        inputs = ["a.sign()", "a", "a.sign()", "a", "a.sign()", "a"][i]
        init = "self.gate=nn.Sequential(nn.Linear(4,32,bias=False),nn.Linear(32,1,bias=False))\n"
        if i in (0, 1):
            init += "self.out=nn.Sequential(nn.Linear(1,16,bias=False),nn.Linear(16,1,bias=False))"
            pre += f"g=(4*self.gate({inputs})).sigmoid()\nreturn self.out((g*b+(1-g)*c).mean(1,keepdim=True))"
        elif i in (2, 3):
            init += "self.route=nn.Sequential(nn.Linear(4,16,bias=False),nn.Linear(16,1,bias=False))"
            pre += f"g=(6*self.gate({inputs})).sigmoid()\nreturn g*self.route(b)+(1-g)*self.route(c)"
        else:
            init += "self.expert=nn.Sequential(nn.Linear(3,24,bias=False),nn.Linear(24,2,bias=False))"
            pre += f"gate=(5*self.gate({inputs})).sigmoid()\np,q=self.expert(torch.stack((b,c,d),-1).mean(1)).chunk(2,1)\nreturn gate*p+(1-gate)*q"
        return src(
            init, pre
        ), "Operating mode should switch between downstream panels. Test " + [
            "sign",
            "continuous",
        ][i % 2] + " gates on " + [
            "pooled panels",
            "shared sensor directions",
            "separate mixtures of panel means",
        ][i // 2] + "."
    if s == "normalized-load":
        pre += """z=x.reshape(-1,4,4)
rms=z.square().mean(-1).clamp_min(1e-9).sqrt()
mag=z.abs().mean(-1)
"""
        if i in (0, 1, 2):
            init = "self.offset=nn.Parameter(torch.tensor(0.))\nself.scale=nn.Sequential(nn.Linear(1,24,bias=False),nn.Linear(24,1,bias=False))"
            if i == 2:
                init += "\nself.pool=nn.Parameter(torch.zeros(1,2))"
                pre += "p=rms[:,:2].lerp(mag[:,:2],self.pool.sigmoid())\n"
            else:
                pre += "p=" + ("rms" if i == 0 else "mag") + "\n"
            pre += "return self.scale(p[:,:1]/(p[:,1:2]+.5*(4*self.offset).exp()))"
        elif i in (3, 4):
            init = "self.normalize=nn.Sequential(nn.Linear(2,24),nn.Tanh(),nn.Linear(24,1))"
            pre += "r=rms[:,1:2]\n"
            pre += (
                "gate=self.normalize(torch.cat((r,(r+.5).reciprocal()),1))\n"
                if i == 3
                else "gate=self.normalize(torch.cat((r,mag[:,1:2]),1))\n"
            )
            pre += "return rms[:,:1]*F.softplus(gate)"
        else:
            init = "self.read=nn.Sequential(nn.Linear(6,32),nn.SiLU(),nn.Linear(32,1))"
            pre += "return self.read(torch.cat([rms[:,:2],mag[:,:2],rms[:,:1]/(.5+rms[:,1:2]),mag[:,:1]/(.5+mag[:,1:2])],1))"
        return (
            src(init, pre),
            "Use "
            + [
                "RMS",
                "mean absolute",
                "learned magnitude",
                "reciprocal gate",
                "two-moment gate",
                "hybrid ratio",
            ][i]
            + " normalization so demand responds to capacity without sensitivity to individual sensor signs.",
        )
    if s == "panel-match":
        pre += "ab=(a*b).mean(1,keepdim=True)\ncd=(c*d).mean(1,keepdim=True)\n"
        if i in (0, 1, 2):
            init = (
                "self.phi=nn.Sequential(nn.Linear(1,24,bias=False),"
                + ["", "nn.Tanh(),", "nn.ReLU(),"][i]
                + "nn.Linear(24,1,bias=False))"
            )
            pre += "return self.phi(ab)-self.phi(cd)"
        else:
            init = (
                "self.phi=nn.Sequential(nn.Linear(2,24,bias=False),"
                + ["", "nn.SiLU(),", "nn.ReLU(),"][i - 3]
                + "nn.Linear(24,1,bias=False))"
            )
            pre += "return self.phi(torch.cat((ab,cd),1))"
        return src(init, pre), "Compress corresponding pair alignments using " + (
            "a shared odd contrast" if i < 3 else "a joint panel readout"
        ) + " with " + [
            "linear",
            "bounded",
            "rectified",
            "linear",
            "smooth",
            "piecewise linear",
        ][i] + " responses."
    if s == "phase-lock":
        n = [6, 8, 6, 8, 12, 10][i]
        init = f"self.freq=nn.Parameter(torch.arange(1.,{n + 1}.))\n"
        pre += "p=a.unsqueeze(-1)*self.freq\n"
        if i % 2:
            pre += "v=torch.cat((p.sin(),p.cos()),2)\n"
            n *= 2
        else:
            pre += "v=p.sin()\n"
        init += (
            f"self.read=nn.Sequential(nn.Linear({n},24,bias=False),"
            + ["", "", "nn.Tanh(),", "nn.SiLU(),", "nn.ReLU(),", ""][i]
            + "nn.Linear(24,1,bias=False))"
        )
        if i == 5:
            pre += "return self.read(v).mean(1)"
        else:
            pre += "return self.read(v.mean(1))"
        return src(
            init, pre
        ), "Share periodic calibration across the four settings and use " + [
            "sine harmonics",
            "paired quadratures",
            "a bounded mixer",
            "a smooth mixer",
            "rectified harmonics",
            "per-setting quadrature processing",
        ][i] + " to suppress irrelevant cross terms."
    if s == "relative-order":
        init, cal, name = calibration(i)
        if i in (1, 4, 5):
            pre += (
                "u=((a-b)*"
                + str({1: 64, 4: 256, 5: 1024}[i])
                + ").tanh().unsqueeze(-1)\n"
            )
        else:
            pre += "u=(a-b).sign().unsqueeze(-1)\n"
        return (
            src(init, pre + cal + "return (z.mean(1)+1)/2"),
            "Share "
            + name
            + " calibration of pairwise order codes. Small positive margins should count alongside large ones.",
        )
    if s == "risk-band":
        if i < 4:
            n = [64, 128, 96, 160][i]
            init = f"""self.edges=nn.Parameter(torch.linspace(-2,2,{n + 1}))
self.out=nn.Linear({n},1,bias=False)
nn.init.zeros_(self.out.weight)"""
            pre += f"""levels=((x.unsqueeze(2)-self.edges)*{[240, 400, 170, 500][i]}).sigmoid()
bins=levels[:,:,:-1]-levels[:,:,1:]
return self.out(bins.sum(1)*2)"""
        else:
            init = "self.shift=nn.Parameter(torch.zeros(2))\nself.gain=nn.Parameter(torch.ones(1))\nself.log_temp=nn.Parameter(torch.ones(1)*4)"
            pre += "e=torch.tensor([0.,1.],device=x.device)+2*self.shift\n"
            pre += "t=(self.log_temp*1.25).exp()\nu=(x.unsqueeze(-1)-e)*t\n"
            if i == 4:
                pre += "z=u.sigmoid()\n"
            else:
                pre += "z=.5+.5*(u*.2).tanh()\n"
            pre += "return self.gain*(z[...,0]-z[...,1]).sum(1,keepdim=True)/4"
        return src(init, pre), "Count intermediate values with " + [
            "broad soft bins",
            "fine soft bins",
            "overlapping bins",
            "sharper bins",
            "two learned sigmoid boundaries",
            "two smooth tanh transitions",
        ][i] + " shared across panels."
    # Element hierarchy with shared nonlinear response and explicit pair binding.
    features = [
        "a*b,c-d",
        "a*b,c,d",
        "a*b,c-d,a,b",
        "a,b,c,d,a*b,c*d",
        "a*b,c-d",
        "a*b,c,d",
    ][i]
    n = features.count(",") + 1
    pre += f"u=torch.stack(({features}),-1)\n"
    if i < 4:
        act = ["nn.Tanh()", "nn.Tanh()", "nn.SiLU()", "nn.Tanh()"][i]
        init = f"self.response=nn.Sequential(nn.Linear({n},48,bias=False),{act},nn.Linear(48,1,bias=False))"
        pre += "return self.response(u).sum(1)"
    else:
        init = f"self.response=nn.Sequential(nn.Linear({n},24,bias=False),nn.Linear(24,1,bias=False),nn.Tanh())\nself.level=nn.Parameter(torch.ones(1))"
        pre += "return self.level*self.response(u).mean(1)*2"
    return (
        src(init, pre),
        "A shared saturating sensor network should expose interaction between panels and compress extreme deviations. Test "
        + features
        + " with "
        + ("a single bounded output." if i >= 4 else "a distributed response."),
    )


def vision(s, i):
    if s == "contrast":
        # Quantized camera levels permit gain estimation from within-scan spacings.
        init = """self.likelihood=nn.Sequential(nn.Linear(3,12),nn.SiLU(),nn.Linear(12,1))
self.temperature=nn.Parameter(torch.tensor(4.))"""
        pre = """z=x.flatten(1)
span=(z.amax(1,keepdim=True)-z.amin(1,keepdim=True)).clamp_min(1e-6)
u=(z-z.amin(1,keepdim=True))/span
levels=torch.arange(12,17,device=x.device,dtype=x.dtype)
candidate=u[:,:,None]*levels
"""
        err = [
            "(candidate-candidate.round()).abs()",
            "(candidate*math.pi).sin().square()",
            "(candidate-candidate.round()).abs()",
            "(candidate*math.pi).sin().abs()",
            "(candidate*math.pi).sin().square()",
            "(candidate-candidate.round()).square()",
        ][i]
        pre += "distance=" + err + "\n"
        dispersion = [
            "distance.mean(1)",
            "distance.mean(1)",
            "distance.amax(1)",
            "distance.mean(1)",
            "distance.amax(1)",
            "distance.amax(1)",
        ][i]
        pre += f"""cost={dispersion}
bias=(levels-16).expand_as(cost)
features=torch.stack((cost,bias,span.expand_as(cost)),-1)
posterior=(self.likelihood(features).squeeze(-1)+bias-self.temperature.exp()*cost).softmax(1)
"""
        if i in (2, 5):
            pre += "candidate=candidate.round()\n"
        if i in (3, 4):
            init += "\nself.log_prior=nn.Parameter(torch.zeros(5))"
            pre += "posterior=(posterior*(self.log_prior*3).exp()).clamp_min(1e-12)\nposterior=posterior/posterior.sum(1,keepdim=True)\n"
        pre += "return (candidate*posterior[:,None,:]).sum(2)/16"
        return (
            src(init, pre),
            "A scan may lack the brightest camera level. Learn a posterior over gains using "
            + [
                "mean lattice distance",
                "periodic disagreement",
                "worst quantization error",
                "absolute periodic error and a level prior",
                "peak periodic error with a prior",
                "squared worst-case error",
            ][i]
            + " to avoid excess stretching.",
        )
    if s == "horizontal-blur":
        # A periodic three-tap binomial point-spread prior is singular at Nyquist.
        # Infer that missing component from feasible pixel bounds and spatial context.
        init = """self.filter_offset=nn.Parameter(torch.zeros(1,1,1,5))
self.mix=nn.Sequential(nn.Conv2d(4,12,(3,1),padding=(1,0)),nn.SiLU(),nn.Conv2d(12,1,1))
nn.init.zeros_(self.mix[-1].weight)
nn.init.zeros_(self.mix[-1].bias)"""
        pre = """k=torch.arange(5,dtype=x.dtype,device=x.device)
transfer=torch.cos(math.pi*k/8).square()
inverse=(k<4).to(x.dtype)/transfer.clamp_min(1.e-4)
response=inverse*(1+0.1*self.filter_offset)
z=torch.fft.irfft(torch.fft.rfft(x,dim=-1)*response,n=8,dim=-1)
a,b=z[...,::2],z[...,1::2]
lo_a,lo_b=a.amin(-1,keepdim=True),b.amin(-1,keepdim=True)
hi_a,hi_b=a.amax(-1,keepdim=True),b.amax(-1,keepdim=True)
lo=torch.maximum(-lo_a,hi_b-1)
hi=torch.minimum(1-hi_a,lo_b)
info=torch.cat([lo_a,lo_b,hi_a,hi_b],1)
offset=self.mix(info)
pattern=1-2*(torch.arange(8,device=x.device)%2)
"""
        if i in (0, 1, 2, 3):
            anchor = ["(hi+lo)/2", "-lo_a", "(lo_b-lo_a)/2", "-z[...,:1]"][i]
            pre += "value=" + anchor + " + 0.25*offset\n"
            if i != 2:
                pre += "value=torch.minimum(torch.maximum(value,lo),hi)\n"
            pre += "return (z+pattern*value).clamp(0,1).flatten(1)"
        else:
            init += "\nself.context=nn.Sequential(nn.Conv2d(2,20,3,padding=1),nn.GELU(),nn.Conv2d(20,1,3,padding=1))"
            pre += "w=self.context(torch.cat((z,x),1))\n"
            if i == 4:
                pre += "value=lo+(hi-lo)*(offset+(w*pattern).sum(3,keepdim=True)).sigmoid()\n"
            else:
                pre += "value=-lo_a+offset*.1+(w*pattern).mean(3,keepdim=True)\n"
            pre += "return (z+pattern*value).clamp(0,1).flatten(1)"
        return (
            src(init, pre),
            "Initialize a learned periodic filter with a binomial blur prior. Infer lost alternating detail via "
            + [
                "a bounded midpoint residual",
                "a dark-background residual",
                "parity balance",
                "edge-based background",
                "local interpolation within feasible bounds",
                "spatial parity correction",
            ][i]
            + ".",
        )
    if s == "line-art":
        # Learn the ink probability for every observed gray level jointly for
        # center and neighborhood. Nested masks turn subtraction into a boundary.
        init = """self.ink=nn.Embedding(17,1)
nn.init.zeros_(self.ink.weight)"""
        pre = """u=F.pad(x,(1,1,1,1))
square=-F.max_pool2d(-u,3,1)
vertical=-F.max_pool2d(-u[:,:,:,1:-1],(3,1),1)
horizontal=-F.max_pool2d(-u[:,:,1:-1,:],(1,3),1)
cross=torch.minimum(vertical,horizontal)
"""
        op = ["cross", "square", "cross", "square", "both", "both"][i]
        if i in (2, 3):
            pre += (
                "edge=-F.max_pool2d(-x,3,1,1)\n"
                if i == 3
                else "edge=torch.minimum(-F.max_pool2d(-x,(3,1),1,(1,0)),-F.max_pool2d(-x,(1,3),1,(0,1)))\n"
            )
        elif op != "both":
            pre += "edge=" + op + "\n"
        else:
            pre += "edge=torch.cat((cross,square),1)\n"
        pre += "v=torch.cat((x,edge),1)\nlevel=(v*16).round().long().clamp(0,16)\n"
        if i in (4, 5):
            init += "\nself.topology=nn.Parameter(torch.zeros(2))"
            if i == 5:
                init += "\nself.basis=nn.Sequential(nn.Linear(17,20,bias=False),nn.Tanh(),nn.Linear(20,1,bias=False))"
                pre += "logit=self.basis(torch.eye(17,device=x.device)[level])+16*self.ink(level)\n"
            else:
                pre += "logit=24*self.ink(level)\n"
            pre += "p=logit.squeeze(-1).sigmoid()\nreturn (p[:,:1]-(p[:,1:]*(16*self.topology).softmax(0)[None,:,None,None]).sum(1,keepdim=True)).flatten(1)"
        else:
            pre += "p=(32*self.ink(level)).squeeze(-1).sigmoid()\nreturn (p[:,:1]-p[:,1:]).flatten(1)"
        return (
            src(init, pre),
            "Learn a shared gray-level ink embedding for the center and its erosion. Their difference should isolate inner edges with "
            + [
                "axial neighbors",
                "full neighborhoods",
                "valid axial neighbors",
                "valid square neighborhoods",
                "a learned neighborhood mixture",
                "a nonlinear mixture",
            ][i]
            + ".",
        )
    # Dense restoration. Include position and support explicitly; batch normalization
    # keeps hidden feature scales stable across the short optimization horizon.
    if s == "interlace":
        pre = """y=x[:,:,::2,:]
z=F.pad(y[:,:,1:,:],(0,0,0,1),mode="replicate")
base=(y+z)/2
e=torch.cat((y,z,z-y),1)
"""
        n = 3
        end = "return torch.stack((y,p.clamp(0,1)),dim=3).flatten(1)"
        reason = "Use a shared odd-row predictor with separate features for the upper and lower observed neighbors."
    if s == "multiple-exposure":
        pre = """w=(6*self.weights).softmax(1)
base=(w*x).sum(1,keepdim=True)
e=torch.cat((base,x-base,base.relu()-(base-1).relu()),1)
"""
        n = 5
        end = "return p.clamp(0,1).flatten(1)"
        reason = "Use a learned fusion followed by a range-aware denoiser."
    if s == "salt":
        pre = """low=(x==0).float()
high=(x==1).float()
avg=F.avg_pool2d(x,3,1,1)
valid=1-low-high
part=F.avg_pool2d(x*valid,3,1,1)/F.avg_pool2d(valid,3,1,1).clamp_min(.01)
base=x
e=torch.cat((x,low,high,x-avg,part),1)
"""
        n = 5
        end = "return (valid*x+(1-valid)*p.clamp(0,1)).flatten(1)"
        reason = "Use local estimates from known clean pixels to suppress isolated impulses only at the two extrema."
    if s == "occluded":
        pre = """v=x[:,1:]
y=x[:,:1]*v
base=F.avg_pool2d(y,5,1,2)/F.avg_pool2d(v,5,1,2).clamp_min(.01)
near=F.avg_pool2d(y,3,1,1)/F.avg_pool2d(v,3,1,1).clamp_min(.01)
e=torch.cat((y,v,near,base),1)
"""
        n = 4
        end = "return (y+(1-v)*p.clamp(0,1)).flatten(1)"
        reason = "Use normalized support at multiple scales and copy visible pixels, so learning is concentrated on the hole."
    if s == "upsample":
        pre = """y=F.avg_pool2d(x,2)
base=y
e=torch.cat((y,y-F.avg_pool2d(y,3,1,1)),1)
"""
        n = 2
        end = (
            "return F.pixel_shuffle(p-p.mean(1,keepdim=True)+y,2).clamp(0,1).flatten(1)"
        )
        reason = "Predict subpixel detail under a zero-mean constraint to preserve the measured low spatial frequencies."
    init = (
        "self.weights=nn.Parameter(torch.zeros(1,3,1,1))\n"
        if s == "multiple-exposure"
        else ""
    )
    if i in (0, 1, 3, 5):
        pre += """r=torch.linspace(-1,1,e.size(2),device=x.device).view(1,1,-1,1).expand_as(e[:,:1])
c=torch.linspace(-1,1,e.size(3),device=x.device).view(1,1,1,-1).expand_as(r)
e=torch.cat((e,r,c,c.square()),1)
"""
        n += 3
    h = [32, 40, 32, 36, 40, 32][i]
    o = 4 if s == "upsample" else 1
    layers = []
    d = n
    for l in range([3, 3, 4, 4, 3, 3][i]):
        k = 5 if i in (1, 4) and l == 0 else 3
        layers.append(f"nn.Conv2d({d},{h},{k},padding={k // 2})")
        if i in (0, 2):
            layers.append(f"nn.BatchNorm2d({h})")
        if i == 3:
            layers.append(f"nn.GroupNorm(4,{h})")
        layers.append("nn.SiLU()" if i in (0, 2, 3) else "nn.GELU()")
        d = h
    layers.append(f"nn.Conv2d({h},{o},3,padding=1)")
    init += "self.block=nn.Sequential(" + ",".join(layers) + ")\n"
    pre += "p=base+self.block(e)\n"
    if i in (4, 5):
        pixels = 16 if s == "upsample" else 32 if s == "interlace" else 64
        init += f"self.context=nn.Sequential(nn.Flatten(),nn.Linear({n * pixels},96),nn.GELU(),nn.Linear(96,{o * pixels}))"
        pre += "p=p+self.context(e).reshape_as(p)\n"
    return src(init, pre + end), reason + " Test " + [
        "position-sensitive normalized filters",
        "wide entry filters with coordinates",
        "a deeper normalized stack",
        "group-normalized coordinate features",
        "a dense global residual",
        "coordinate-aware global and local paths",
    ][i] + "."


def slm(s, i):
    # Orient each side from the prediction boundary outward. Keep symbol classes
    # explicit so rare spellings can share lexical and syntactic features.
    init = """b=torch.arange(129)
lo=(b>=97)&(b<=122)
hi=(b>=65)&(b<=90)
num=(b>=48)&(b<=57)
blank=(b==32)|(b==9)
lex=torch.stack([lo,hi,num,blank,b==10,b==95,b==46,b==39,b==34,b==96,b==40,b==41,b==91,b==93,b==123,b==125,b==44,b==58,b==61,b==35,b==92,(b==33)|(b==63),(b==43)|(b==45)|(b==42)|(b==47),(b==60)|(b==62)],1)
self.register_buffer("lex",lex.float())
self.embed=nn.Embedding(129,12)
"""
    sides = {
        "letter-case": ["x[:,:12].flip(1)", "x[:,12:]"],
        "list-boundary": ["x[:,:18].flip(1)", "x[:,18:]"],
        "literal-style": ["x"],
    }.get(s, ["x.flip(1)"])
    reason = {
        "call-or-index": "The terminal name and its introduction should distinguish a callable from an indexed variable.",
        "letter-case": "Case depends on nearby capitals, sentence boundaries and whether the gap is internal to a name.",
        "line-wrap": "Capture current line extent and nesting to distinguish indentation or horizontal space from line termination.",
        "list-boundary": "A slice has characteristic bracket context and a colon often precedes a newline. Compare both sides.",
        "literal-style": "Matching quotes are strong evidence. Preserve the nearest quote type and account for escaping.",
        "member-access": "The most recent identifier and the character introducing it reveal naming style.",
        "operator-end": "An unmatched opening delimiter and recent assignment punctuation should predict the terminating symbol.",
    }[s]
    size = 0
    init += (
        "self.phrase=nn.Sequential(nn.Conv1d(36,32,"
        + ("5,padding=2" if i == 2 else "3,padding=1")
        + "),nn.GELU())\n"
    )
    if i in (3, 4):
        init += "self.rnn=nn.GRU(36,24,batch_first=True)\n"
    if i == 5:
        init += "self.focus=nn.Linear(32,1)\n"
    body = "parts=[]\n"
    for side in sides:
        body += "seq=" + side + "\n"
        body += """tags=self.lex[seq]
u=torch.cat((tags*2,self.embed(seq)*0.45),-1)
phr=self.phrase(u.transpose(1,2)).transpose(1,2)
name=(tags[:,:,:3].sum(2)>0)
space=tags[:,:,3]>0
counts=tags.sum(1)
balance=counts[:,10:16:2]-counts[:,11:16:2]
start=(~space).long().argmax(1,keepdim=True)
nonblank=u.gather(1,start[:,:,None].expand(-1,-1,36)).squeeze(1)
parts.extend([tags[:,:2].flatten(1)*2,nonblank,counts.sqrt(),balance,phr[:,0],phr.mean(1)])
"""
        size += 48 + 36 + 24 + 3 + 32 + 32
        if s in ("call-or-index", "member-access", "operator-end"):
            if s != "member-access":
                body += "name=name|(seq==95)\n"
            body += """mask=name.cumprod(1)
length=mask.sum(1,keepdim=True)
before=length.clamp_max(seq.size(1)-1)
boundary=u.gather(1,before[:,:,None].expand(-1,-1,36)).squeeze(1)
identity=(phr*mask[:,:,None]).sum(1)/length.clamp_min(1).sqrt()
first=u.gather(1,(length-1).clamp_min(0)[:,:,None].expand(-1,-1,36)).squeeze(1)
parts.extend([identity,first,boundary,length/4])
"""
            size += 32 + 36 + 36 + 1
        if s in ("letter-case", "list-boundary", "operator-end", "line-wrap"):
            body += """line=(seq!=10).cumprod(1)
recent=(tags*line[:,:,None]).sum(1)
parts.extend([recent.sqrt(),recent[:,10:16:2]-recent[:,11:16:2],line.mean(1,keepdim=True,dtype=torch.float32),space.cumprod(1).sum(1,keepdim=True)/4])
"""
            size += 24 + 3 + 2
        if s == "literal-style":
            body += """quotation=(seq==39)|(seq==34)
escaped=F.pad((seq[:,:-1]==92).float(),(1,0))
clean=quotation.float()*(1-escaped)
first=clean*(clean.cumsum(1)==1)
opening=(tags*first[:,:,None]).sum(1)
quote_words=(phr*first[:,:,None]).sum(1)
parts.extend([opening*3,quote_words,(quotation[:,:,None]*tags).sum(1).sqrt()])
"""
            size += 24 + 32 + 24
        if i in (0, 2):
            body += "parts.append(phr.amax(1))\n"
            size += 32
        if i in (1, 4):
            body += "parts.append(u[:,:3].flatten(1))\n"
            size += 108
        if i in (3, 4):
            body += "parts.append(self.rnn(u.flip(1))[1][0])\n"
            size += 24
        if i == 5:
            body += "parts.append((self.focus(phr).softmax(1)*phr).sum(1))\n"
            size += 32
    drop = [0.3, 0.4, 0.35, 0.25, 0.4, 0.25][i]
    init += f"self.head=nn.Sequential(nn.Dropout({drop / 2}),nn.Linear({size},64),nn.GELU(),nn.Dropout({drop}),nn.Linear(64,2))"
    body += "return self.head(torch.cat(parts,1))"
    return src(init, body), reason + " Test " + [
        "pooled local motifs",
        "explicit trigrams",
        "wider local motifs",
        "recurrent context",
        "recurrent context with trigrams",
        "learned motif salience",
    ][i] + "."


def propose(p, t, h):
    """Return model source and a hypothesis for the next Discovery trial."""
    make = {
        "slm": slm,
        "gr": gr,
        "dnn": dnn,
        "tabular": tabular,
        "sets": sets,
        "temporal": temporal,
        "vision": vision,
    }[t["family"]]
    index = len(h) - 2
    # Compare two initial interventions. Favor nearby variations when a mechanism
    # already works, and try a wider departure when both miss the control.
    control = h[1]["validation"]["score"]
    higher = t["metric"] == "ndcg@10"

    def improves(score):
        return score > control if higher else score < control

    ids = []
    # Replay the decision rule so even a failed trial with missing source is consumed.
    for j in range(index + 1):
        remaining = [a for a in range(6) if a not in ids]
        measured = [(r.get("validation") or {}).get("score") for r in h[2 : 2 + j]]
        near = j < 2 or any(v is not None and improves(v) for v in measured)
        i = min(remaining) if near else max(remaining)
        ids.append(i)
    source, why = make(t["slug"], ids[-1])
    goal = control + 0.005 if higher else 0.97 * control
    target = "at least" if higher else "at most"
    return (
        source,
        why
        + f" Reject as a sufficient improvement unless mean validation {t['metric']} is {target} {goal:.6g}.",
    )
