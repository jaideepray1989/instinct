"""Shared scorer. Each wave is immutable once recorded. Only scores go back to labs."""
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from design import CHANNELS, DOMAINS, FAMILIES, WAVES, WIDTH, WORK, allocation, read, sha, write

DISCOUNT = 1. / np.log2(2. + np.arange(10))


def load(path):
    spec = importlib.util.spec_from_file_location("proposal", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.score


def arrays(stage, domain):
    folder = WORK/stage/domain
    def get(name):
        return torch.from_numpy(np.load(folder/(name+".npy"), mmap_mode="c"))
    return get, {k: get(k) for k in CHANNELS}, get("mask"), get("y")


def decode(bits, counts):
    hits = (bits[:, None] >> np.arange(10)) & 1
    ideal = DISCOUNT.cumsum()[np.minimum(10,counts)-1]
    return np.stack([(hits @ DISCOUNT)/ideal, hits.sum(1)/counts, hits.any(1)], axis=1)


@torch.inference_mode()
def evaluate(data, seed, domain, family, jobs, strict=False):
    get, common, mask, y = data
    base = get(f"{seed}-{family}")
    bits = {k: [] for k in jobs}
    errors, seconds = {}, dict.fromkeys(jobs, 0.)
    counts = y.sum(1).numpy()
    for lo in range(0, len(base), 256):
        sl = slice(lo, lo+256)
        inputs = {name: arr[sl] for name,arr in common.items()}
        inputs["base"] = base[sl]
        inputs["neural"] = base[sl]-2*inputs["forward"]-5*inputs["title"]-.3*inputs["pop"]
        for key, (trial, fn) in jobs.items():
            if key in errors:
                continue
            start = time.process_time()
            try:
                pred = fn(trial, domain, family, dict(inputs)) if trial else inputs["base"]
                if (pred.shape != inputs["base"].shape or not pred.is_floating_point()
                        or not torch.isfinite(pred).all()):
                    raise ValueError("Expected finite [batch,items] floating scores")
                ids = pred.masked_fill(mask[sl], -torch.inf).topk(10, dim=1).indices
                hits = y[sl].gather(1, ids).numpy()
                bits[key].append((hits @ (1 << np.arange(10))).astype("<u2"))
            except Exception as exc:
                if strict:
                    raise
                errors[key] = f"{type(exc).__name__} {str(exc)[:150]}"
            seconds[key] += time.process_time()-start
    result = {}
    for key, pieces in bits.items():
        if key in errors:
            result[key] = (None, errors[key], None, seconds[key])
        else:
            ranks = np.concatenate(pieces)
            result[key] = (float(decode(ranks, counts)[:,0].mean()), None, ranks, seconds[key])
    return result, counts


def stage(folder, wave):
    info = allocation()[folder.name]
    assert folder.resolve() == WORK/"labs"/folder.name and wave in WAVES
    if wave == 2 and read(folder/"scores1.json")["program"] != sha(folder/"wave1.py"):
        raise ValueError("Changed submitted program")
    output = folder/f"scores{wave}.json"
    if output.exists():
        raise ValueError("Already scored")
    path = folder/f"wave{wave}.py"
    fn = load(path)
    trials = list(range(1+(wave-1)*WIDTH, 1+wave*WIDTH))
    jobs = {0:(0,None), **{t:(t,fn) for t in trials}}
    rows = {}
    for domain in DOMAINS:
        data = arrays("val", domain)
        for family in FAMILIES:
            cell = f"{domain}/{family}"
            scored, _ = evaluate(data, info["seed"], domain, family, jobs)
            rows[cell] = [dict(trial=k, ndcg=score, error=error, cpu=cpu)
                          for k, (score,error,_,cpu) in scored.items()]
            print(cell, " ".join(f"{t}={s:.7f}" if s is not None else f"{t}={e}"
                                 for t,(s,e,_,_) in scored.items()), flush=True)
    write(output, dict(program=sha(path), scores=rows))


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    stage(Path.cwd(), int(sys.argv[1]))
