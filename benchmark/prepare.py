"""Build strict timestamp groups. Never use review text, ratings or test counts as features."""
import ast
import gzip
import hashlib
import json
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modelgrove.search import Vectors

WORK = Path(".work")
DOMAINS = dict(ml100k=None, instruments="Musical_Instruments", music="Digital_Music")
HISTORY = 20


def events(domain):
    if domain is None:
        with zipfile.ZipFile(WORK / "ml-100k.zip") as z:
            names = {}
            for row in z.read("ml-100k/u.item").decode("latin1").splitlines():
                key, title, *_ = row.split("|")
                names[key] = title
            records = []
            for row in z.read("ml-100k/u.data").decode().splitlines():
                u, i, _, t = row.split()
                records.append((u, i, int(t)))
        return records, names
    with gzip.open(WORK / f"reviews_{domain}_5.json.gz") as f:
        records = [(x["reviewerID"], x["asin"], x["unixReviewTime"]) for x in map(json.loads, f)]
    ids = {i for _, i, _ in records}
    names = {}
    with gzip.open(WORK / f"meta_{domain}.json.gz", "rt") as f:
        for row in f:
            match = re.search(r"'asin': '([^']+)'", row)
            if match and match[1] in ids:
                obj = ast.literal_eval(row)
                names[obj["asin"]] = obj.get("title", "").strip()
    return records, names


def split(records):
    # Keep the first interaction for each pair. A target can never be in its prefix.
    ids = sorted({i for _, i, _ in records})
    lookup = {x: i for i, x in enumerate(ids)}
    groups, seen = defaultdict(lambda: defaultdict(list)), set()
    for u, i, t in sorted(records, key=lambda a: (a[0], a[2], a[1])):
        if (u, i) not in seen:
            groups[u][t].append(lookup[i])
            seen.add((u, i))
    pop = np.zeros(len(ids), dtype=np.int64)
    parts = {"train": [], "val": [], "test": []}
    for user in sorted(groups):
        timeline = list(groups[user].values())
        if len(timeline) < 4:
            continue
        history = []
        for j, targets in enumerate(timeline):
            stage = "test" if j == len(timeline)-1 else "val" if j == len(timeline)-2 else "train"
            if stage == "train":
                pop[targets] += 1
            if j:
                x = ([-1] * HISTORY + history)[-HISTORY:]
                if stage == "train":
                    parts[stage].extend((x, i) for i in targets)
                else:
                    parts[stage].append((x, history.copy(), targets))
            history.extend(targets)
    return ids, pop, parts, len(groups)


def partition(features):
    # Five recursive median cuts along random directions give 32 balanced semantic codes.
    rng = np.random.default_rng(878)
    blocks = [np.arange(len(features))]
    for _ in range(5):
        scores = features @ rng.normal(size=features.shape[1])
        blocks = [half for b in blocks for half in np.array_split(b[np.argsort(scores[b], kind="stable")], 2)]
    return np.concatenate(blocks)


def prepare(name, encoder):
    records, names = events(DOMAINS[name])
    ids, pop, parts, n = split(records)
    titles = [names.get(i) or "Unknown title" for i in ids]
    vectors = encoder.get(titles)
    features = np.asarray([vectors[t] for t in titles], dtype=np.float32)
    train_x, train_y = map(np.asarray, zip(*parts["train"]))
    stat = dict(source_users=n, users=len(parts["val"]), events=len(records), items=len(ids),
                missing_titles=titles.count("Unknown title"), train_pairs=len(train_y),
                train_events=int(pop.sum()), train_unseen_items=int((pop == 0).sum()))
    np.savez(WORK / f"{name}_train.npz", x=train_x, y=train_y, pop=pop, text=features,
             order=partition(features))
    for split_name in ["val", "test"]:
        rows = parts[split_name]
        mask = np.zeros((len(rows), len(ids)), dtype=bool)
        labels = np.zeros_like(mask)
        for j, (_, prefix, targets) in enumerate(rows):
            mask[j, prefix] = True
            labels[j, targets] = True
        assert not (mask & labels).any()
        stat[split_name + "_targets"] = int(labels.sum())
        stat[split_name + "_cold_targets"] = int(labels[:, pop == 0].sum())
        np.savez(WORK / f"{name}_{split_name}.npz", x=np.asarray([r[0] for r in rows]),
                 mask=mask, y=labels)
    for stage in ["train", "val", "test"]:
        with np.load(WORK / f"{name}_{stage}.npz") as data:
            stat[stage + "_hash"] = hashlib.sha256(b"".join(data[k].tobytes() for k in data)).hexdigest()
    print(name, stat, flush=True)
    return stat


if __name__ == "__main__":
    torch.set_num_threads(3)
    enc = Vectors(".work/encoder")
    stats = {d: prepare(d, enc) for d in DOMAINS}
    Path("results/datasets.json").write_text(json.dumps(stats, indent=2) + "\n")
