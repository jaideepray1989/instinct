"""Fitness harness shared by the live validation environments and the blind refit."""
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import random
import signal
import sys
import time
import traceback

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from models import NextItem
from train import evaluate

TASKS = [(d, f) for d in ("ml100k", "instruments", "music") for f in ("gr", "slm", "dnn")]
SEEDS = (2129, 2273, 2389, 2647, 2851)
REFITS = (5101, 5501, 5801, 6101, 6907)
ARMS = ("control", "raw", "graph", "memory")
CPU_CAP = 4.0
CACHE = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dataset(domain, split):
    if (domain, split) not in CACHE:
        file = ROOT.parent / ".work" / f"{domain}_{split}.npz"
        with np.load(file) as z:
            CACHE[domain, split] = {k: torch.from_numpy(z[k]) for k in z}
    return CACHE[domain, split]


def expired(*_):
    raise TimeoutError("4 CPU second limit per fit")


def evaluate_one(source, d, f, seed, trial, split="val", limit=True):
    started = time.process_time()
    pack = {k: v.clone() for k, v in dataset(d, "train").items()}
    part = dataset(d, split)
    info = dict(domain=d, model=f, seed=seed, trial=trial)
    mask = None
    if limit:
        signal.signal(signal.SIGPROF, expired)
        signal.setitimer(signal.ITIMER_PROF, CPU_CAP)
    try:
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        if trial == 1:
            net, lr, idea = NextItem(f, 0, pack), .003, "Unmodified starter"
        else:
            net, lr, idea = source.build(d, f, trial, pack)
        assert isinstance(idea, str) and len(idea) <= 240
        n = sum(p.numel() for p in net.parameters())
        assert 0 < n <= 1000000, n
        info.update(idea=idea, lr=lr, params=n)
        optimizer = torch.optim.AdamW(net.parameters(), lr=lr)
        generator = torch.Generator().manual_seed(91253 + seed)
        losses = []
        for epoch in range(5):
            torch.manual_seed(seed * 101 + epoch)
            order = torch.randperm(len(pack["x"]), generator=generator)[:4096]
            net.train()
            total = 0.
            for idx in order.split(256):
                optimizer.zero_grad(set_to_none=True)
                out = net(pack["x"][idx])
                loss = F.cross_entropy(out, pack["y"][idx])
                loss.backward()
                optimizer.step()
                total += float(loss.detach()) * len(idx)
            losses.append(round(total/len(order), 6))
        assert all(map(math.isfinite, losses)), "Nonfinite loss"
        results, mask, _ = evaluate(net, part, pack["pop"])
        info.update(losses=losses, ndcg=round(float(results[0]), 10),
                    recall=round(float(results[1]), 10), hit=round(float(results[2]), 10))
    except Exception as exc:
        if split == "test":
            raise
        info.update(error=f"{type(exc).__name__} {str(exc)[:150]}", ndcg=None)
    finally:
        signal.setitimer(signal.ITIMER_PROF, 0)
    info["cpu"] = round(time.process_time()-started, 5)
    return info, mask


def init():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    # Load AdamW dependencies outside the time allowance.
    torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))])


def stage(folder, run, wave):
    import multiprocessing as mp
    sys.path.insert(0, str(folder))
    module = importlib.import_module(f"wave{wave}")
    assert module.__file__ == str(folder / f"wave{wave}.py")
    for j in range(1, wave):
        path = folder / f"wave{j}.py"
        assert sha(path) == json.loads((folder/f"scores{j}.json").read_text())["source"]
    record = folder / f"scores{wave}.json"
    if record.exists():
        raise RuntimeError("Wave is already scored")
    for d in ("ml100k", "instruments", "music"):
        dataset(d, "train")
        dataset(d, "val")
    trials = range(5 * (wave - 1)+1, 5 * wave + 1)
    jobs = [(d, f, SEEDS[run-1], i) for d, f in TASKS for i in trials]
    global PROPOSAL
    PROPOSAL = module
    with mp.get_context("fork").Pool(int(os.getenv("WORKERS", "2"))) as pool:
        rows = pool.map(one, jobs, chunksize=1)
    payload = dict(source=sha(folder/f"wave{wave}.py"), rows=rows)
    with record.open("x") as fp:
        json.dump(payload, fp, separators=(",", ":"))
        fp.write("\n")
    for d, f in TASKS:
        cell = [r for r in rows if r["domain"] == d and r["model"] == f]
        print(d, f, " ".join(f"{r['trial']}={r['ndcg']:.5f}" if r["ndcg"] is not None
                              else f"{r['trial']}={r['error'][:75]}" for r in cell))


def one(job):
    return evaluate_one(PROPOSAL, *job)[0]


if __name__ == "__main__":
    init()
    folder = Path.cwd()
    stage(folder, int(folder.name[1:]), int(sys.argv[1]))
