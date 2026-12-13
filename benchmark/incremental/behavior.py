"""Exploratory check of what the submitted code uses. No ranking labels or new trials."""
import csv
import json

import torch

from design import ARMS, DOMAINS, FAMILIES, OUT, WORK, allocation, read
from engine import arrays, load
from lock import PROGRAMS, validate


def changed(x, y):
    return (x-y).abs().max().item() > 1e-4


def probe(score, trial, domain, family, x):
    def run(**updates):
        return score(trial, domain, family, dict(x, **updates))

    scores = run()
    baseline = x["base"]
    without_neural = run(neural=torch.zeros_like(x["neural"]), base=baseline-x["neural"])
    flags = {"neural": changed(scores, without_neural)}
    for k in ("graph", "same_day", "reverse", "recent", "desc_c", "category", "brand", "decay"):
        with_zero = run(**{k: torch.zeros_like(x[k])})
        flags[k] = changed(scores, with_zero)
        if k == "desc_c":
            flags["description_weight_3"] = not changed(scores-with_zero, 3*x[k])
            flags["starter_plus_description_only"] = not changed(scores, baseline+3*x[k])
    return flags


@torch.inference_mode()
def inspect():
    selection = validate()
    if read(WORK/"val.json") != read(OUT/"validation_inputs.json"):
        raise ValueError("Different validation inputs")
    rows = {}
    for d in DOMAINS:
        get, common, _, _ = arrays("val", d)
        for name, info in allocation().items():
            functions = [load(PROGRAMS/name/f"wave{w}.py") for w in (1,2)]
            records = rows.setdefault(name, {})
            for family in FAMILIES:
                cell = f"{d}/{family}"
                x = {key: v[:64] for key,v in common.items()}
                x["base"] = get(f"{info['seed']}-{family}")[:64]
                x["neural"] = x["base"]-2*x["forward"]-5*x["title"]-.3*x["pop"]
                records[cell] = {}
                for label, t in (("first", 1), ("selected", selection[name][cell][1])):
                    fn = functions[(t-1)//3] if t else lambda t,d,f,x: x["base"]
                    records[cell][label] = probe(fn, t, d, family, x)
    return rows


def count(rows):
    result = {}
    for arm in ARMS:
        names = [n for n,v in allocation().items() if v["arm"] == arm]
        result[arm] = {}
        for stage in ("first", "selected"):
            keys = next(iter(rows[names[0]].values()))[stage]
            result[arm][stage] = {
                k: sum(all(cell[stage][k] for cell in rows[n].values()) for n in names)
                for k in keys
            }
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    rows = inspect()
    counts = count(rows)
    with (OUT/"behavior.csv").open("w", newline="") as fp:
        table = csv.writer(fp, lineterminator="\n")
        table.writerow(["session", "task", "stage", *counts["original"]["first"]])
        for name in sorted(rows):
            for task, stages in rows[name].items():
                for stage, fields in stages.items():
                    table.writerow([name, task, stage, *map(int, fields.values())])
    (OUT/"behavior.json").write_text(json.dumps(counts, indent=2)+"\n")
    print(json.dumps(counts, indent=2))
