"""Fit the complete validation grid, or fresh refits of the locked finalists only."""
import argparse
import csv
import gzip
import hashlib
import json
import multiprocessing as mp
import os
import time
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from models import NextItem
from protocol import BATCH, DATA, EPOCHS, EXAMPLES, MODELS, REFIT_SEEDS, VALID_SEEDS, bits

OUT = Path("results")
WORK = Path(".work")
WEIGHTS = 1. / np.log2(2. + np.arange(10))


@lru_cache(None)
def data(domain, split):
    with np.load(WORK / f"{domain}_{split}.npz") as z:
        return {k: torch.from_numpy(z[k]) for k in z}


def metrics(hits, counts):
    ideal = WEIGHTS.cumsum()[np.minimum(counts, 10) - 1]
    return np.column_stack(((hits @ WEIGHTS) / ideal, hits.sum(1) / counts, hits.any(1)))


@torch.inference_mode()
def evaluate(net, part, pop):
    if net is not None:
        net.eval()
    all_hits = []
    for lo in range(0, len(part["x"]), 512):
        section = slice(lo, lo + 512)
        x = part["x"][section]
        pred = net(x) if net is not None else pop.float().expand(len(x), -1).clone()
        pred.masked_fill_(part["mask"][section], -torch.inf)
        top = pred.topk(10, dim=1).indices
        all_hits.append(part["y"][section].gather(1, top))
    hits = torch.cat(all_hits).numpy()
    counts = part["y"].numpy().sum(axis=1)
    return metrics(hits, counts).mean(0), (hits @ (1 << np.arange(10))).astype("<u2"), counts


def fit(job):
    domain, family, recipe, seed, stage = job
    started = time.perf_counter()
    train, val = data(domain, "train"), data(domain, "val")
    torch.manual_seed(seed)
    net = NextItem(family, recipe, train)
    optim = torch.optim.AdamW(net.parameters(), lr=.01 if bits(recipe)[2] else .003)
    sampler = torch.Generator().manual_seed(seed + 91253)
    curves, losses = [], []
    for epoch in range(EPOCHS):
        net.train()
        torch.manual_seed(seed * 101 + epoch)
        indices = torch.randperm(len(train["x"]), generator=sampler)[:EXAMPLES]
        total = 0.
        for batch in indices.split(BATCH):
            optim.zero_grad(set_to_none=True)
            pred = net(train["x"][batch])
            objective = F.nll_loss if family == "gr" else F.cross_entropy
            loss = objective(pred, train["y"][batch])
            loss.backward()
            optim.step()
            total += loss.item() * len(batch)
        losses.append(total / len(indices))
        curves.append(evaluate(net, val, train["pop"])[0][0])
    assert np.isfinite(losses + curves).all()
    info = dict(domain=domain, model=family, recipe=recipe, seed=seed,
                parameters=sum(p.numel() for p in net.parameters()))
    for tag, series in [("train_loss", losses), ("val", curves)]:
        info.update({f"{tag}_{i+1}": round(float(v), 10) for i, v in enumerate(series)})
    if stage == "refit":
        scores, masks, _ = evaluate(net, data(domain, "test"), train["pop"])
        for key, score in zip(("ndcg", "recall", "hit"), scores):
            info[key] = round(float(score), 10)
        masks.tofile(WORK / f"{domain}-{family}-{recipe}-{seed}.bin")
    info["seconds"] = round(time.perf_counter() - started, 4)
    return info


def jobs(stage):
    if stage == "validation":
        for d, m, r, s in product(DATA, MODELS, range(32), VALID_SEEDS):
            yield d, m, r, s, stage
    else:
        lock = json.loads((OUT / "lock.json").read_text())
        for filename, sha in lock["hashes"].items():
            assert hashlib.sha256(Path(filename).read_bytes()).hexdigest() == sha, filename
        for key, recipes in lock["finalists"].items():
            d, m = key.split("/")
            for r, s in product(recipes, REFIT_SEEDS):
                yield d, m, r, s, stage


def write_hits(rows):
    for d in DATA:
        scores, popularity, counts = evaluate(None, data(d, "test"), data(d, "train")["pop"])
        header = {"counts": counts.tolist(), "popularity": popularity.tolist()}
        for row in rows:
            if row["domain"] != d:
                continue
            key = "{model}-{recipe}-{seed}".format(**row)
            masks = np.fromfile(WORK / f"{d}-{key}.bin", dtype="<u2")
            assert masks.shape == counts.shape
            header[key] = masks.tolist()
        buf = json.dumps(header, separators=(",", ":")).encode()
        (OUT / f"hits-{d}.json.gz").write_bytes(gzip.compress(buf, mtime=0))


def run(stage, workers):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    tasks = list(jobs(stage))
    for d, split in product(DATA, ("train", "val", "test") if stage == "refit" else ("train", "val")):
        data(d, split)
    print(stage, len(tasks), "fits", flush=True)
    start = time.perf_counter()
    rows = []
    with mp.get_context("fork").Pool(workers) as pool:
        with (WORK / f"{stage}.jsonl").open("w") as log:
            for row in pool.imap_unordered(fit, tasks):
                rows.append(row)
                print(json.dumps(row), file=log, flush=True)
                if len(rows) % 30 == 0 or len(rows) == len(tasks):
                    print(len(rows), row["domain"], row["model"], round(time.perf_counter()-start, 1),
                          "seconds", flush=True)
    rows.sort(key=lambda r: (r["domain"], r["model"], r["recipe"], r["seed"]))
    with (OUT / f"{stage}.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if stage == "refit":
        write_hits(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["validation", "refit"])
    parser.add_argument("--workers", default=min(7, os.cpu_count() or 1), type=int)
    args = parser.parse_args()
    run(args.stage, args.workers)
