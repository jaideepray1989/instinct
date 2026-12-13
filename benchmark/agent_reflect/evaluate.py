"""Run archived model code, or recompute inference from the published hit masks."""
import csv
import json
import runpy
import sys

from design import ARMS, OUT, SCREEN, SHARED
import lock


def summarize():
    import analyze
    result, scores = analyze.summarize()
    def labels(x):
        if not isinstance(x,dict):
            return x
        rename = dict(original=ARMS[0], expanded=ARMS[1])
        return {rename.get(k,k):labels(v) for k,v in x.items()}
    result = labels(result)
    result["arm_order"] = list(ARMS)
    (OUT/"summary.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    with (OUT/"pairs.csv").open("w",newline="") as fp:
        table = csv.writer(fp,lineterminator="\n")
        table.writerow(["pair","seed","metric",*ARMS,"delta"])
        for i,seed in enumerate(SCREEN):
            for key,m in scores.items():
                table.writerow([i+1,seed,key,m[0,i],m[1,i],m[1,i]-m[0,i]])
    print(result["test6"])


if __name__=="__main__":
    if sys.argv[1:] == ["summary"]:
        summarize()
    else:
        runpy.run_path(str(SHARED/"refit.py"),run_name="__main__")
