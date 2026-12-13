"""Export task-level means or verify the primary result offline. Never export individual ranks."""
import csv
import itertools
import sys

import numpy as np

from design import ARMS, DOMAINS, FAMILIES, OUT, REFIT, SCREEN, allocation, read
import analyze
from lock import validate

FIELDS = ("session","family","refit","ndcg3","ndcg6","recall6","hit6")


def export():
    validate()
    scores,_ = analyze.heldout()
    for i,domain in enumerate(DOMAINS):
        with (OUT/f"{domain}.csv").open("w",newline="") as fp:
            writer = csv.writer(fp,lineterminator="\n")
            writer.writerow(FIELDS)
            for session,(arm,pair) in sorted(analyze.assignments().items()):
                for j,family in enumerate(FAMILIES):
                    for s,seed in enumerate(REFIT):
                        metrics = scores[arm,pair,i,j,s]
                        writer.writerow([session,family,seed,metrics[0,0],*metrics[1]])


def verify():
    validate()
    values = np.full((2,len(SCREEN),len(DOMAINS),len(FAMILIES),len(REFIT),4),np.nan)
    for i,d in enumerate(DOMAINS):
        with (OUT/f"{d}.csv").open() as fp:
            for row in csv.DictReader(fp):
                assignment = allocation()[row["session"]]
                arm,pair = ARMS.index(assignment["arm"]),assignment["pair"]-1
                key = arm,pair,i,FAMILIES.index(row["family"]),REFIT.index(int(row["refit"]))
                if not np.isnan(values[key]).all():
                    raise ValueError("Duplicate score")
                values[key] = [float(row[m]) for m in FIELDS[3:]]
    if not (np.isfinite(values) & (values >= 0) & (values <= 1)).all():
        raise ValueError("Incomplete or invalid aggregate archive")
    expected = read(OUT/"summary.json")
    for j,metric in enumerate(("test3","test6","recall","hit")):
        result = analyze.paired(values[...,j].mean((2,3,4)))
        for key,value in result.items():
            field = {"original":ARMS[0],"expanded":ARMS[1]}.get(key,key)
            np.testing.assert_allclose(value,expected[metric][field],atol=1e-12,rtol=0)
    delta = (values[1,...,1]-values[0,...,1]).mean((1,2,3))
    p = sum(abs(np.mean(delta*s))>=abs(delta.mean())-1e-14
            for s in itertools.product((-1,1),repeat=len(delta)))/2**len(delta)
    np.testing.assert_allclose(p,expected["test6"]["p"])
    return dict(no_kb=values[0,...,1].mean().item(),reflect=values[1,...,1].mean().item(),
                delta=delta.mean().item(),wins=int((delta>0).sum()),p=float(p))


if __name__=="__main__":
    if sys.argv[1:]==["export"]:
        export()
    elif sys.argv[1:]:
        raise ValueError("Use aggregate.py [export]")
    print(verify())
