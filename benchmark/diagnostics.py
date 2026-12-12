"""Measure the decisions changed by context and the probability assigned to useful edits."""
import json

import numpy as np

from analyze import CELLS, OUT, P, read, write
from protocol import BUDGETS, PATH_SEEDS


def main():
    paths = {(r["domain"], r["model"], r["arm"], int(r["path_seed"]), int(r["trial"])): r
             for r in read("paths.csv.gz")}
    edits = read("edits.csv")
    priors = json.loads((OUT / "priors.json").read_text())
    rows = []
    for d, m in CELLS:
        x = [r for r in edits if r["domain"] == d and r["model"] == m]
        for other in ("no_kb", "placebo"):
            delta = np.array([float(r["kb"])-float(r[other]) for r in x])
            gain = np.array([float(r["single_gain"]) for r in x])
            for b in BUDGETS:
                pairs = [(paths[d, m, "kb", s, b], paths[d, m, other, s, b]) for s in PATH_SEEDS]
                changed = sum(l["winner"] != r["winner"] for l, r in pairs)
                better = sum(float(l["best"]) > float(r["best"]) for l, r in pairs)
                rows.append(dict(domain=d, model=m, comparison="kb-"+other, budget=b, paths=P,
                                 changed=changed, improved=better, worsened=changed-better,
                                 first_move_total_variation=np.abs(delta).sum()/2,
                                 expected_first_incumbent_delta=delta @ np.maximum(0, gain),
                                 extra_input_tokens=sum(priors[f"{d}/{m}/kb"]["tokens"])
                                 -sum(priors[f"{d}/{m}/{other}"]["tokens"])))
    write("decisions.csv", rows)


if __name__ == "__main__":
    main()
