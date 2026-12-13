"""Precompute the same inputs for every agent and condition. Scores stay in scratch."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import torch
import torch.nn.functional as F

from design import CHANNELS, DOMAINS, FAMILIES, HERE, OUT, REFIT, SCREEN, WORK, read, sha, write
from packs import ages, catalog_groups, side, split
from study import fit
from pilot import Probe


def centered(x):
    keep = x.norm(dim=1) > 0
    result = x.clone()
    result[keep] -= result[keep].mean(0)
    return F.normalize(result)


def channels(p, train, edges, x, days):
    idx = x[:, -5:].clamp_min(0)
    valid = (x[:, -5:] >= 0).float()
    n = valid.sum(1, keepdim=True).clamp_min(1)

    def total(matrix, width=5):
        return sum(matrix[i] * w[:, None] for i, w in zip(idx[:, -width:].T, valid[:, -width:].T))

    def similarity(table, weights=valid):
        return F.normalize((table[idx] * weights.unsqueeze(-1)).sum(1)) @ table.T

    return dict(title=similarity(train["text"]), title_c=similarity(p["title_c"]),
                desc=similarity(p["desc"]), desc_c=similarity(p["desc_c"]),
                brand=total(p["maker"])/n, category=total(p["leaf"])/n,
                forward=torch.log1p(total(edges["mixed"])), recent=torch.log1p(total(edges["recent"], 3)),
                reverse=torch.log1p(total(edges["mixed"].T)), same_day=torch.log1p(100*total(p["tied"])),
                graph=torch.log1p(100*total(p["graph"])),
                decay=similarity(train["text"], valid*torch.exp2(-days/90)),
                pop=train["pop"].float().log1p().expand(len(x), -1),
                length=n.expand(-1, len(train["pop"])))


def build(domain, stage, seeds):
    train, target = split(domain, "train"), split(domain, stage)
    p = side(domain)
    for k, t in p.items():
        if hashlib.sha256(t.numpy().tobytes()).hexdigest() != read(OUT/"input_hashes.json")[domain]["digests"][k]:
            raise ValueError(f"Feature hash mismatch {domain}/{k}")
    p.update(desc_c=centered(p["desc"]), title_c=centered(train["text"]))
    days = ages(catalog_groups(domain)[1], target["x"][:, -5:], stage)
    edges = {k: Probe("dnn", k, train).edges for k in ("mixed", "recent")}
    dest = WORK / stage / domain
    dest.mkdir(parents=True, exist_ok=True)
    shape = tuple(target["mask"].shape)
    np.save(dest/"mask.npy", target["mask"].numpy())
    np.save(dest/"y.npy", target["y"].numpy())
    def open_array(key):
        return np.lib.format.open_memmap(dest/f"{key}.npy", mode="w+", dtype="<f4", shape=shape)
    maps = {name: open_array(name) for name in CHANNELS}
    for lo in range(0, len(days), 256):
        sl = slice(lo, lo+256)
        batch = channels(p, train, edges, target["x"][sl], days[sl])
        for name in CHANNELS:
            maps[name][sl] = batch[name].numpy()
    del maps, edges, p
    for seed in seeds:
        for family in FAMILIES:
            net, _ = fit(train, family, seed)
            result = open_array(f"{seed}-{family}")
            with torch.inference_mode():
                for lo in range(0, len(days), 512):
                    sl = slice(lo, lo+512)
                    result[sl] = net(target["x"][sl]).numpy()
            del result
        print(domain, stage, seed, flush=True)
    return {path.name: sha(path) for path in sorted(dest.glob("*.npy"))}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["val","test"])
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.stage == "test":
        from lock import validate
        validate()
    manifest = {d: build(d, args.stage, SCREEN if args.stage == "val" else REFIT) for d in DOMAINS}
    write(WORK/f"{args.stage}.json", manifest)
