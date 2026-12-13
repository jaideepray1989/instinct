"""Patio catalog features and train-only neighborhoods. No target labels in this module."""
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
WORK = HERE.parent / "native" / ".work"
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from modelgrove.search import Vectors


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_inputs():
    for line in (WORK.parent / "auxiliary.sha256").read_text().splitlines():
        expected, name = line.split()
        if "Patio" in name and sha(WORK / name) != expected:
            raise ValueError(f"Unexpected source {name}")
    with gzip.open(WORK / "reviews_Patio_Lawn_and_Garden_5.json.gz", "rt") as fp:
        events = [(r["reviewerID"], r["asin"], r["unixReviewTime"]) for r in map(json.loads, fp)]
    ids = sorted({item for _, item, _ in events})
    index = {key: i for i, key in enumerate(ids)}
    users, seen = defaultdict(lambda: defaultdict(list)), set()
    for user, item, timestamp in sorted(events, key=lambda e: (e[0], e[2], e[1])):
        if (user, item) not in seen:
            users[user][timestamp].append(index[item])
            seen.add((user, item))
    groups = [sorted(users[u].items()) for u in sorted(users) if len(users[u]) >= 4]
    catalog = {}
    with gzip.open(WORK / "meta_Patio_Lawn_and_Garden.json.gz", "rt") as fp:
        for row in fp:
            match = re.search(r"'asin': '([^']+)'", row)
            if match and match[1] in index:
                item = ast.literal_eval(row)
                catalog[item["asin"]] = {k: item.get(k) for k in ("brand", "categories", "description")}
    return [catalog[i] for i in ids], groups


def descriptions(catalog, encoder):
    texts = [str(r["description"] or "").strip() for r in catalog]
    present = torch.tensor([bool(x) for x in texts])
    encoded = Vectors(str(encoder)).get(sorted({s for s in texts if s}))
    features = torch.tensor([encoded.get(t, [0.] * 384) for t in texts])
    features[present] -= features[present].mean(0)
    return F.normalize(features, dim=1)


def training_graphs(groups, pop):
    # Only the training date groups contribute edges. Include the first observed date.
    incidence = torch.zeros(len(groups), len(pop))
    tied = torch.zeros(len(pop), len(pop))
    for u, history in enumerate(groups):
        for _, items in history[:-2]:
            incidence[u, items] = 1
            if len(items) > 1:
                for i in items:
                    tied[i, items] += 1. / (len(items)-1)
    tied.fill_diagonal_(0)
    if not torch.equal(incidence.sum(0).long(), pop):
        raise ValueError("Training histories disagree with the pilot")
    # Item block of squared, symmetrically normalized bipartite adjacency.
    b = incidence * incidence.sum(1, keepdim=True).clamp_min(1).rsqrt()
    b *= pop.float().clamp_min(1).rsqrt()
    graph = b.T @ b
    scale = (1 + pop.float()).rsqrt()
    return tied * scale[:, None] * scale[None, :], graph.fill_diagonal_(0)


def ages(groups, x, stage):
    result = torch.zeros_like(x, dtype=torch.float)
    for u, history in enumerate(groups):
        observed = history[:-2] if stage == "val" else history[:-1]
        recent = [(i, date) for date, items in observed for i in items][-x.size(1):]
        if [i for i, _ in recent] != x[u, x[u] >= 0].tolist():
            raise ValueError("Query history differs from the frozen split")
        result[u, -len(recent):] = torch.tensor([(recent[-1][1]-d)/86400 for _, d in recent])
    return result


def overlap(keys):
    # A missing field never matches a second missing field. Multiple paths count at most once.
    groups = defaultdict(list)
    scores = torch.zeros(len(keys), len(keys))
    for i, values in enumerate(keys):
        for value in values:
            groups[value].append(i)
    for members in groups.values():
        scores[torch.tensor(members)[:, None], members] = 1.
    return scores


def adjustments(catalog, groups, train, x, stage, edges, encoder, need_text=True):
    x = x[:, -5:]
    valid, idx = (x >= 0).float(), x.clamp_min(0)
    pop, titles = train["pop"], train["text"]

    def total(matrix):
        return sum(matrix[items] * weight[:, None] for items, weight in zip(idx.T, valid.T))

    def average_match(values):
        return 2 * total(overlap(values)) / valid.sum(1, keepdim=True).clamp_min(1)

    def cosine(table, weights):
        mean = (table[idx] * weights.unsqueeze(-1)).sum(1)
        return F.normalize(mean, dim=1) @ table.T

    brand = [(item["brand"] or "").strip().casefold() for item in catalog]
    paths = [{tuple(p) for p in row["categories"] or [] if p} for row in catalog]
    leaf = average_match(paths)
    maker = average_match([{b} if b else set() for b in brand])
    tied, graph = training_graphs(groups, pop)
    same_day = 2 * torch.log1p(100 * total(tied))
    walk = 2 * torch.log1p(100 * total(graph))
    days = ages(groups, x, stage)
    base_titles = 5 * cosine(titles, valid)
    out = dict(mixed=0., leaf=leaf, brand=maker, attributes=leaf+maker,
               intervals=5*cosine(titles, valid*torch.exp2(-days/90))-base_titles,
               same_day=same_day, reverse=2*torch.log1p(total(edges.T)), graph=walk,
               combined=leaf+maker+same_day+walk, no_pop=-.3*pop.float().log1p(),
               no_title=-base_titles)
    if need_text:
        out["description"] = 3 * cosine(descriptions(catalog, encoder), valid)
    return out
