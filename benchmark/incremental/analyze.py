"""Paired inference on one independent unit per pair of agent sessions."""
import csv
import gzip
import itertools
import json
from pathlib import Path

import numpy as np

from design import ARMS, DOMAINS, FAMILIES, OUT, REFIT, SCREEN, TASKS, allocation, read, sha
from lock import ARCHIVE, LOCK, validate

R = len(SCREEN)
D = len(DOMAINS)
S = len(REFIT)
F = len(FAMILIES)
METRICS = ("ndcg", "recall", "hit")
DRAWS = 10000
WEIGHT = 1. / np.log2(2. + np.arange(10))


def assignments():
    return {n: (ARMS.index(m["arm"]), m["pair"]-1) for n,m in allocation().items()}


def sign_flip(delta):
    flips = np.array(list(itertools.product((-1,1),repeat=len(delta))))
    return float(np.mean(np.abs(flips @ delta) >= abs(delta.sum())-1e-14))


def paired(x):
    # Input [arm, pair]. Domain, family and training-seed averages precede inference.
    delta = x[1]-x[0]
    rng = np.random.default_rng(74173)
    boot = delta[rng.integers(len(delta),size=(DRAWS,len(delta)))].mean(axis=1)
    return dict(original=float(x[0].mean()),expanded=float(x[1].mean()),
                delta=float(delta.mean()),relative=float(delta.mean()/x[0].mean()),
                wins=int((delta>0).sum()),ties=int((delta==0).sum()),
                p=sign_flip(delta),ci95_pairs=np.quantile(boot,[.025,.975]).tolist())


def joint(errors):
    # errors[d] has shape [agent pair, training seed, user] after family averaging.
    rng = np.random.default_rng(83111)
    values = []
    for start in range(0,DRAWS,125):
        n = min(125,DRAWS-start)
        pc = rng.multinomial(R,np.ones(R)/R,size=n)/R
        sc = rng.multinomial(S,np.ones(S)/S,size=n)/S
        weights = (pc[:,:,None]*sc[:,None,:]).reshape(n,R*S)
        estimate = np.zeros(n)
        for cube in errors:
            u = cube.shape[2]
            scores = weights @ cube.reshape(R*S,u)
            draws = rng.integers(u,size=(n,u))
            estimate += np.take_along_axis(scores,draws,axis=1).mean(1)/D
        values.extend(estimate)
    return np.quantile(values,[.025,.975]).tolist()


def validation():
    ids = assignments()
    data = np.full((2,R,D,F,7),np.nan)
    with gzip.open(ARCHIVE,"rt") as fp:
        for r in map(json.loads,fp):
            arm,pair = ids[r["lab"]]
            d,f = r["cell"].split("/")
            data[arm,pair,DOMAINS.index(d),FAMILIES.index(f),r["trial"]] = (
                -1 if r["ndcg"] is None else r["ndcg"])
    assert np.isfinite(data).all() and np.array_equal(data[0,...,0],data[1,...,0])
    return data


def metrics(bits, counts):
    hits = (bits[:, None] >> np.arange(10)) & 1
    ideal = WEIGHT.cumsum()[np.minimum(counts,10)-1]
    ndcg = (hits*WEIGHT).sum(1)/ideal
    return ndcg, [ndcg.mean(), (hits.sum(1)/counts).mean(), hits.any(1).mean()]


def heldout():
    audit = read(OUT/"audit.json")
    assert audit["validation"]["lock_sha256"]==sha(LOCK)
    scores = np.full((2,R,D,F,S,2,3),np.nan)
    diffs = []
    ids = assignments()
    for i,d in enumerate(DOMAINS):
        for s,seed in enumerate(REFIT):
            path = OUT/f"hits-{d}-{seed}.npz"
            assert sha(path)==audit["test"][path.name]
            with np.load(path) as data:
                counts = data["counts"]
                if s==0:
                    diffs.append(np.zeros((R,S,len(counts))))
                for name,(arm,pair) in ids.items():
                    for j,f in enumerate(FAMILIES):
                        for b,attempts in enumerate((3,6)):
                            ranks = data[f"{f}/{name}/{attempts}"]
                            ndcg, row = metrics(ranks,counts)
                            scores[arm,pair,i,j,s,b] = row
                            if attempts==6:
                                diffs[i][pair,s] += (2*arm-1)*ndcg/F
    assert np.isfinite(scores).all()
    assert abs(np.mean([x.mean() for x in diffs]) -
               (scores[1,...,1,0].mean()-scores[0,...,1,0].mean()))<1e-12
    return scores, diffs


def summarize():
    validate()
    val = validation()
    curve = np.maximum.accumulate(val,axis=-1)
    test,diffs = heldout()
    final = test[...,1,0]
    outcomes = dict(test6=final.mean((2,3,4)),test3=test[...,0,0].mean((2,3,4)),
                    recall=test[...,1,1].mean((2,3,4)),hit=test[...,1,2].mean((2,3,4)),
                    val_area=curve[...,1:].mean((2,3,4)), val6=curve[...,6].mean((2,3)),
                    improved_fraction=(val[...,1:] > val[...,0:1]).mean((2,3,4)))
    result = {k:paired(v) for k,v in outcomes.items()}
    result["test6"]["ci95_pairs_seeds_users"] = joint(diffs)
    result["failures"] = (val<0).sum(axis=(1,2,3,4)).tolist()
    result["curve"] = curve.mean((1,2,3)).tolist()
    result["domain"] = {d:paired(final[:,:,i].mean((2,3))) for i,d in enumerate(DOMAINS)}
    result["family"] = {f:paired(final[:,:,:,j].mean((2,3))) for j,f in enumerate(FAMILIES)}
    result["by_task"] = {f"{d}/{f}":paired(final[:,:,i,j].mean(2))
                         for i,d in enumerate(DOMAINS) for j,f in enumerate(FAMILIES)}
    return result, outcomes


if __name__=="__main__":
    result, by_pair = summarize()
    (OUT/"summary.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    with (OUT/"pairs.csv").open("w",newline="") as fp:
        table = csv.writer(fp,lineterminator="\n")
        table.writerow(["pair","seed","metric","original","expanded","delta"])
        for i,seed in enumerate(SCREEN):
            for key,m in by_pair.items():
                table.writerow([i+1,seed,key,m[0,i],m[1,i],m[1,i]-m[0,i]])
    print(json.dumps(result["test6"],indent=2))
