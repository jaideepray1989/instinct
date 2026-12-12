"""Validation-only diagnostic on the first refit seed, performed after selection."""
import csv
import multiprocessing as mp
import random

import numpy as np
import torch

from engine import REFITS, TASKS, NextItem, dataset, evaluate, evaluate_one, init
from refit import OUT, check, select


def compare(job):
    lab, d, family, trial = job
    seed = REFITS[0]
    source = select(lab, trial)
    train = {k: v.clone() for k, v in dataset(d, "train").items()}
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = (NextItem(family, 0, train) if trial == 1 else source.build(d, family, trial, train)[0])
    before = evaluate(model, dataset(d, "val"), train["pop"])[0][0]
    del model, train
    row, _ = evaluate_one(source, d, family, seed, trial, "val", limit=False)
    if row["ndcg"] is None:
        raise RuntimeError(row["error"])
    return [lab, d, family, trial, seed, round(float(before), 10), row["ndcg"]]


if __name__ == "__main__":
    init()
    lock = check()
    jobs = [(*key.split("/"), picks["20"]) for key, picks in lock["choices"].items()]
    jobs.extend(("starter", d, f, 1) for d, f in TASKS)
    with mp.get_context("fork").Pool(5) as pool:
        rows = pool.map(compare, jobs, chunksize=1)
    with (OUT/"initialization.csv").open("w") as fp:
        w = csv.writer(fp, lineterminator="\n")
        w.writerow(["lab", "domain", "model", "trial", "seed", "untrained", "trained"])
        w.writerows(rows)
