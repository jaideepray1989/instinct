"""Build matching feature inputs for the two transfer domains. No model scores."""
import ast
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
WORK = HERE/".work"
DATA = BENCH/".work"
sys.path[:0] = [str(BENCH/"patio"), str(BENCH), str(BENCH.parent)]
from features import training_graphs, overlap, ages
from modelgrove.search import Vectors

DOMAINS = {"instruments": "Musical_Instruments", "music": "Digital_Music"}
FAMILIES = ("gr", "slm", "dnn")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_files():
    for line in (BENCH/"inputs.sha256").read_text().splitlines():
        expected, filename = line.split()
        if filename.startswith("encoder/") or any(name in filename for name in DOMAINS.values()):
            if sha(DATA/filename) != expected:
                raise ValueError(filename)


def split(d, part):
    expected = json.loads((BENCH/"results/datasets.json").read_text())[d][part+"_hash"]
    with np.load(DATA/f"{d}_{part}.npz") as data:
        if hashlib.sha256(b"".join(data[k].tobytes() for k in data)).hexdigest() != expected:
            raise ValueError(f"Mismatch in {d} {part}")
        return {k: torch.from_numpy(data[k]) for k in data}


def catalog_groups(d):
    label = DOMAINS[d]
    with gzip.open(DATA/f"reviews_{label}_5.json.gz", "rt") as fp:
        events = sorted((r["reviewerID"], r["unixReviewTime"], r["asin"]) for r in map(json.loads, fp))
    ids = sorted({i for _, _, i in events})
    idx = {v: i for i, v in enumerate(ids)}
    user, seen = defaultdict(lambda: defaultdict(list)), set()
    for u, ts, item in events:
        if (u, item) not in seen:
            user[u][ts].append(idx[item])
            seen.add((u, item))
    groups = [sorted(history.items()) for history in user.values() if len(history) >= 4]
    meta = {}
    with gzip.open(DATA/f"meta_{label}.json.gz", "rt") as fp:
        for line in fp:
            m = re.search(r"'asin': '([^']+)'", line)
            if m and m[1] in idx:
                obj = ast.literal_eval(line)
                meta[m[1]] = {k: obj.get(k) for k in ("description", "categories", "brand")}
    return [meta.get(i, {}) for i in ids], groups


def prepare(d):
    catalog, groups = catalog_groups(d)
    train = split(d, "train")
    desc = [str(item.get("description") or "").strip() for item in catalog]
    # Similar lengths in the same batch reduce padding. Use only product metadata.
    unique = sorted({s for s in desc if s}, key=lambda s: (len(s), s))
    enc = Vectors(str(DATA/"encoder")).encode(unique)
    vectors = torch.tensor([enc.get(s, [0.]*384) for s in desc])
    brand = [(item.get("brand") or "").casefold().strip() for item in catalog]
    paths = [{tuple(p) for p in item.get("categories") or [] if p} for item in catalog]
    tied, graph = training_graphs(groups, train["pop"])
    result = dict(desc=vectors, maker=overlap([{b} if b else set() for b in brand]),
                  leaf=overlap(paths), tied=tied, graph=graph)
    np.savez(WORK/f"{d}.npz", **{k: v.numpy() for k, v in result.items()})
    return dict(items=len(desc), descriptions=sum(map(bool, desc)), brands=sum(map(bool, brand)),
                paths=sum(map(bool, paths)), users=len(groups),
                digests={k: hashlib.sha256(v.numpy().tobytes()).hexdigest() for k, v in result.items()})


def side(d):
    with np.load(WORK/f"{d}.npz") as pack:
        return {k: torch.from_numpy(pack[k]) for k in pack}


if __name__ == "__main__":
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    check_files()
    WORK.mkdir(exist_ok=True)
    stats = {}
    for d in DOMAINS:
        stats[d] = prepare(d)
        print(d, stats[d], flush=True)
    (WORK/"packs.json").write_text(json.dumps(stats, indent=2)+"\n")
