"""Descriptive validation-only checks. No metric or winner is recomputed here."""
from collections import Counter
import gzip
import json

import torch

from design import ARMS, DOMAINS, FAMILIES, OUT, WORK, allocation, read
from engine import arrays, load
from lock import PROGRAMS, validate


@torch.inference_mode()
def check():
    winners = validate()
    torch.set_num_threads(1)
    with gzip.open(OUT/"decisions.json.gz","rt") as fp:
        reviews = json.load(fp)
    summary = {}
    for arm in ARMS:
        labs = [n for n,v in allocation().items() if v["arm"]==arm]
        probes = {}
        for d in DOMAINS:
            get, common, _, _ = arrays("val",d)
            for n in labs:
                funcs = [load(PROGRAMS/n/f"wave{w}.py") for w in (1,2)]
                for f in FAMILIES:
                    task = d+"/"+f
                    x = {k:v[:32] for k,v in common.items()}
                    x["base"] = get(f"{allocation()[n]['seed']}-{f}")[:32]
                    neural = x["base"]-2*x["forward"]-5*x["title"]-.3*x["pop"]
                    x["neural"] = neural
                    probes[n,task] = {}
                    for t in range(1,7):
                        fn = funcs[(t-1)//3]
                        scores = fn(t,d,f,dict(x))
                        def changes(**diff):
                            modified = fn(t,d,f,dict(x,**diff))
                            return (modified-scores).abs().max().item()>1e-4
                        probes[n,task][t] = dict(
                            neural=changes(neural=torch.zeros_like(neural),base=x["base"]-neural),
                            centered_description=changes(desc_c=torch.zeros_like(neural)),
                            graph=changes(graph=torch.zeros_like(neural)))
        def count(fn):
            return {field:sum(row[fn(n,c)][field] for (n,c),row in probes.items() if fn(n,c))
                    for field in ("neural","centered_description","graph")}
        summary[arm] = dict(
            first=count(lambda n,c:1),
            selected=count(lambda n,c:winners[n][c][1]),
            starter_kept=sum(winners[n][c][1]==0 for n,c in probes),
            without_neural=[[n,c,t] for (n,c),row in probes.items() for t in row if not row[t]["neural"]])
        if arm=="reflect":
            for w in (0,1):
                choices = [v for n in labs for v in reviews[n][w]["decisions"].values()]
                summary[arm]["wave"+str(w+1)] = dict(
                    choices=dict(Counter(c["choice"] or "abstain" for c in choices)),
                    status=dict(Counter(c["status"] for c in choices)))
    return summary


if __name__=="__main__":
    result = check()
    (OUT/"usage.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    print(result)
