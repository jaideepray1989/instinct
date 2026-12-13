"""Replay submitted code on validation. Only a frozen selection can reach test."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

from design import DOMAINS,FAMILIES,HERE,OUT,REFIT,WAVES,WIDTH,WORK,allocation,read,sha,write
from engine import arrays, evaluate, load
from lock import ARCHIVE, LOCK, PROGRAMS, validate


def functions(folder):
    return {w:load(folder/f"wave{w}.py") for w in WAVES}


def job(trial, funcs):
    return (trial, funcs[(trial-1)//WIDTH+1] if trial else None)


def replay_one(name):
    path = PROGRAMS/name
    if not path.is_dir():
        path = WORK/"labs"/name
    fns = functions(path)
    jobs = {i:job(i, fns) for i in range(7)}
    info = allocation()[name]
    results = {}
    for d in DOMAINS:
        data = arrays("val",d)
        for f in FAMILIES:
            scores, _ = evaluate(data,info["seed"],d,f,jobs)
            results[f"{d}/{f}"] = [scores[i][0] for i in range(7)]
    return name,dict(scores=results,programs=[sha(path/f"wave{w}.py") for w in WAVES])


def check_replay():
    validate()
    replay = {n:read(WORK/f"replay-{n}.json") for n in allocation()}
    errors = []
    with gzip.open(ARCHIVE,"rt") as fp:
        for r in map(json.loads,fp):
            n = r["lab"]
            item = replay[n]
            if item["programs"] != [sha(PROGRAMS/n/f"wave{w}.py") for w in WAVES]:
                raise ValueError("Replayed a different program")
            actual = item["scores"][r["cell"]][r["trial"]]
            if (actual is None)!=(r["ndcg"] is None):
                raise ValueError("Changed eligibility")
            errors.append(abs((actual or 0) - (r["ndcg"] or 0)))
    if max(errors)>1e-9:
        raise ValueError("Validation replay mismatch")
    return dict(records=len(errors),max_abs_error=max(errors),lock_sha256=sha(LOCK))


def heldout_one(args):
    d, seed = args
    selection = read(LOCK)["winners"]
    data = arrays("test",d)
    funcs = {name:functions(PROGRAMS/name) for name in selection}
    ranks = {}
    for family in FAMILIES:
        cell = f"{d}/{family}"
        jobs = {("start",0):(0,None)}
        for name in selection:
            for trial in selection[name][cell]:
                if trial:
                    jobs[name,trial] = job(trial,funcs[name])
        results, counts = evaluate(data,seed,d,family,jobs,strict=True)
        ranks["counts"] = counts.astype("<u2")
        ranks[family+"/start"] = results["start",0][2]
        for name in selection:
            for i, trial in enumerate(selection[name][cell]):
                ranks[f"{family}/{name}/{3*(i+1)}"] = results[(name,trial) if trial else ("start",0)][2]
    fn = OUT/f"hits-{d}-{seed}.npz"
    with fn.open("xb") as fp:
        np.savez_compressed(fp,**ranks)
    return fn.name,sha(fn)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("val","test"))
    ap.add_argument("--labs", nargs="+", choices=sorted(allocation()))
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.stage=="test":
        report = check_replay()
        print(report,flush=True)
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context("fork")) as pool:
        if args.stage=="val":
            names = args.labs or list(allocation())
            for name,out in pool.map(replay_one,names):
                path = WORK/f"replay-{name}.json"
                if path.exists():
                    if read(path)!=out:
                        raise ValueError("Replay mismatch")
                else:
                    write(path,out)
                print(name,flush=True)
        else:
            rows = {}
            for name,hash_value in pool.map(heldout_one,[(d,s) for d in DOMAINS for s in REFIT]):
                rows[name] = hash_value
                print(name,flush=True)
            write(OUT/"audit.json",dict(validation=report,test=rows))
