"""CPU only, excluding language model inference, corpus preparation and shared refits."""
import csv
import math

import numpy as np

from analyze import inputs, output, sign_flip, weights, OUT, ARMS, RUNS, CELLS


def main():
    _, _, _, cpu = inputs()
    seconds = cpu.sum(-1).mean(-1)  # One twenty-slot search for a dataset and family
    with (OUT/"pilot_cpu.csv").open() as fp:
        charges = list(csv.DictReader(fp))
    assert sum(int(r["fits"]) for r in charges) == 162
    pilot = sum(float(r["seconds"]) for r in charges)
    cost = []
    for i, name in enumerate(ARMS):
        upfront = pilot if name == "memory" else 0.
        cost.append(dict(arm=name, total_search_cpu=cpu[i].sum(), per_search=seconds[i].mean(),
                         auxiliary=upfront, combined_cpu=cpu[i].sum()+upfront,
                         combined_per_search=(cpu[i].sum()+upfront)/(RUNS*len(CELLS))))
    output("cost.csv", cost)
    weights_run = weights(np.random.default_rng(503), RUNS)
    diffs = []
    for i in range(1, 4):
        paired = seconds[i]-seconds[0]
        rel = (weights_run @ seconds[i])/(weights_run @ seconds[0])-1
        lo, hi = np.quantile(rel, [.025, .975])
        diffs.append(dict(arm=ARMS[i], delta_cpu=paired.mean(),
                          relative_pct=100*paired.mean()/seconds[0].mean(), lo_pct=100*lo, hi_pct=100*hi,
                          fewer_cpu=int((paired<0).sum()), p=sign_flip(paired)))
    output("cost_contrasts.csv", diffs)
    saving = seconds[0].mean()-seconds[3].mean()
    print("Number of searches to recover auxiliary CPU at the observed mean saving:",
          math.ceil(pilot/saving) if saving > 0 else "no savings")
    print("Combined CPU difference vs no KB:", 100*(cost[3]["combined_cpu"]/cost[0]["combined_cpu"]-1))


if __name__ == "__main__":
    main()
