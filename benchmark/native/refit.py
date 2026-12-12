"""Fresh-seed refits. Never use a refit to choose a model."""
import argparse
import csv
import gzip
import importlib
import json
import multiprocessing as mp
import sys
from itertools import product
from pathlib import Path

from engine import TASKS, REFITS, dataset, evaluate_one, init, sha

OUT = Path("results")
WORK = Path(".work")
BASE_PATH = sys.path.copy()


def select(lab, trial):
    folder = Path("programs", lab).resolve()
    sys.path[:] = [str(folder), *BASE_PATH]
    for i in range(1, 5):
        sys.modules.pop(f"wave{i}", None)
    import models
    sys.modules["starter"] = models
    return importlib.import_module(f"wave{(trial-1)//5+1}") if trial > 1 else None


def score(job):
    lab, d, f, trial, seed = job
    source = select(lab, trial)
    result, mask = evaluate_one(source, d, f, seed, trial, split="test", limit=False)
    key = f"{lab}/{d}/{f}/{seed}"
    (WORK/"refits"/(key.replace("/", "-")+".bin")).write_bytes(mask.tobytes())
    return dict(lab=lab, **result)


def check():
    lock = json.loads((OUT/"selection.json").read_text())
    for path, fingerprint in lock["hashes"].items():
        if sha(path) != fingerprint:
            raise ValueError(f"Changed input: {path}")
    for d in {d for d, f in TASKS}:
        import hashlib
        for split in ("train", "test"):
            fingerprint = hashlib.sha256(b"".join(x.numpy().tobytes() for x in dataset(d, split).values()))
            assert fingerprint.hexdigest() == json.loads(Path("../results/datasets.json").read_text())[d][split+"_hash"]
    return lock


def run(workers):
    init()
    lock = check()
    (WORK/"refits").mkdir(exist_ok=True, parents=True)
    jobs = [(*k.split("/"), pick["20"], s) for k, pick in lock["choices"].items() for s in REFITS]
    jobs.extend(("starter", d, f, 1, seed) for (d, f), seed in product(TASKS, REFITS))
    print(len(jobs), "refits", flush=True)
    rows = []
    with mp.get_context("fork").Pool(workers, maxtasksperchild=50) as pool:
        with (WORK/"refits.jsonl").open("w") as fp:
            for r in pool.imap_unordered(score, jobs, chunksize=1):
                print(json.dumps(r), file=fp, flush=True)
                rows.append(r)
                if len(rows) % 50 == 0:
                    print(len(rows), flush=True)
    rows.sort(key=lambda r: (r["lab"], r["domain"], r["model"], r["seed"]))
    filename = OUT/"refits.jsonl.gz"
    filename.write_bytes(gzip.compress("".join(json.dumps(r, separators=(",", ":"))+"\n"
                                                for r in rows).encode(), mtime=0))
    for d in sorted({d for d, f in TASKS}):
        counts = dataset(d, "test")["y"].numpy().sum(1).astype("<u2")
        with (OUT/f"{d}.u16.gz").open("wb") as f:
            parts = [counts.tobytes()]
            for r in rows:
                if r["domain"] != d:
                    continue
                name = "{lab}-{domain}-{model}-{seed}.bin".format(**r)
                data = (WORK/"refits"/name).read_bytes()
                assert len(data) == counts.nbytes
                parts.append(data)
            f.write(gzip.compress(b"".join(parts), mtime=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    run(parser.parse_args().workers)
