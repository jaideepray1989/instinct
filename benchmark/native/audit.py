"""Check the cap, code dependencies and the loss of accuracy at initialization."""
import csv
import json
from pathlib import Path

import numpy as np
from analyze import inputs, lines, output, OUT, ARMS, CELLS, RUNS


def audit():
    lock, mapping, scores, cpu = inputs()
    unchecked = scores.copy()
    error_types = {a: {} for a in ARMS}
    failures = []
    for r in lines("validation.jsonl.gz"):
        if "error" not in r:
            assert r["cpu"] <= 4
            continue
        group = r["arm"]
        if "late_ndcg" in r:
            unchecked[ARMS.index(group), r["run"]-1, CELLS.index((r["domain"], r["model"])),
                      r["trial"]-1] = r["late_ndcg"]
        desc = r["error"].split(" ")[0]
        error_types[group][desc] = error_types[group].get(desc, 0)+1
        failures.append({k: r.get(k, "") for k in ("lab", "domain", "model", "trial", "cpu", "error", "late_ndcg")})
    output("errors.csv", failures)
    records = []
    raw = list(csv.DictReader((OUT/"initialization.csv").open()))
    assert len(raw) == len(CELLS) * (1+RUNS*len(ARMS))
    for i, arm in enumerate(ARMS):
        for family in ("all", "gr", "slm", "dnn"):
            entries = [r for r in raw if r["lab"] != "starter" and mapping[r["lab"][0]] == i
                       and family in ("all", r["model"])]
            ids = [j for j, (d, f) in enumerate(CELLS) if family in ("all", f)]
            assert len(entries) == RUNS * len(ids)
            before = np.array([float(r["untrained"]) for r in entries])
            after = np.array([float(r["trained"]) for r in entries])
            current = scores[i][:, ids]
            uncapped = unchecked[i][:, ids]
            records.append(dict(arm=arm, family=family, init_val=before.mean(), fit_val=after.mean(),
                                training_gain=(after-before).mean(), improved_fits=int((after>before).sum()),
                                selected=len(entries), failures=int(np.sum(current<0)),
                                late=int(np.sum(uncapped>current)),
                                switched=int(np.sum(current.argmax(2)!=uncapped.argmax(2))),
                                late_change=float((uncapped.max(2)-current.max(2)).mean())))
    output("diagnostics.csv", records)
    print("Failed slots by condition", error_types)


if __name__ == "__main__":
    audit()
