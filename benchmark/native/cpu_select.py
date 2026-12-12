"""Lock the time-matched secondary comparison using validation only."""
import json
import numpy as np
from analyze import inputs, OUT, CELLS, RUNS, ARMS


def cutoffs():
    lock, arms, val, cpu = inputs()
    common = cpu.sum(-1).min(0)
    choices = {}
    for arm, name in enumerate(ARMS):
        for run in range(RUNS):
            lab = lock["ids"][name]+str(run+1)
            for i, (d, f) in enumerate(CELLS):
                budget = common[run, i]
                costs = cpu[arm,run,i].cumsum()
                n = int((costs <= budget+1e-7).sum())
                assert n >= 1
                best = int(val[arm,run,i,:n].argmax())+1
                key = f"{lab}/{d}/{f}"
                choices[key] = dict(seconds=round(budget,6), used=round(costs[n-1],6),
                                    slots=n, trial=best, changed=best != lock["choices"][key]["20"])
    return choices


if __name__ == "__main__":
    picks = cutoffs()
    (OUT/"cpu_selection.json").write_text(json.dumps(picks,indent=1)+"\n")
    print(len(picks), sum(p["changed"] for p in picks.values()), "changed choices")
