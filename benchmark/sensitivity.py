"""Exploratory validation-only check. Does the eight-trial result survive more search seeds?"""
import csv
import gzip
import io
import json
import logging
import multiprocessing as mp
import os
from itertools import product

import numpy as np

from evolve import OUT, search, validation
from protocol import DATA, MODELS, PRIMARY


def sample(pair):
    d, m = pair
    priors = json.loads((OUT / "priors.json").read_text())
    values = validation()[pair]
    rows = []
    for seed in range(10000, 10512):
        row = [d, m, seed]
        for arm in ["no_kb", "kb", "placebo"]:
            weights = np.array(priors[f"{d}/{m}/{arm}"]["log_weights"])
            loop = search(m, arm, seed, weights, values.__getitem__)
            path = [next(loop) for _ in range(PRIMARY)]
            row.extend([round(float(np.mean([float(x[-1]) for x in path])), 12), path[-1][-1]])
        rows.append(row)
    return rows


if __name__ == "__main__":
    assert os.environ["PYTHONHASHSEED"] == "0"
    logging.disable(logging.INFO)
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["domain", "model", "path_seed"] +
                    [f"{arm}_{measure}" for arm in ("no_kb", "kb", "placebo")
                     for measure in ("aubc", "best")])
    with mp.get_context("fork").Pool(4) as pool:
        for rows in pool.map(sample, product(DATA, MODELS)):
            writer.writerows(rows)
    (OUT / "sensitivity.csv.gz").write_bytes(gzip.compress(buf.getvalue().encode(), mtime=0))
