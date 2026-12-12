"""Retime the one-off auxiliary fits, verifying the pilot scores before estimating cost."""
import csv
from itertools import product
import multiprocessing as mp
from pathlib import Path
import time

import torch
from pilot import CORPORA, SEEDS, job

OUT = Path("results")


def timed_job(key):
    t0 = time.process_time()
    rows = job(key)
    return [*key, len(rows), round(time.process_time()-t0, 6)], rows


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))])
    keys = list(product(CORPORA, ("gr","slm","dnn"), SEEDS))
    with mp.get_context("fork").Pool(6) as pool:
        results = pool.map(timed_job, keys, chunksize=1)
    with (OUT / "pilot.csv").open() as fp:
        previous = list(csv.reader(fp))[1:]
    observed = [list(map(str, row)) for _, rows in results for row in rows]
    assert observed == previous
    with (OUT / "pilot_cpu.csv").open("w") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(["domain","model","seed","fits","seconds"])
        writer.writerows(el[0] for el in results)
    print("Reproduced", len(observed), "auxiliary fits in", sum(el[0][-1] for el in results), "CPU seconds")
