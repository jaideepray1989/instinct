"""Locked validation and independent confirmation. Run from any directory."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from time import process_time

import numpy as np
import torch
import torch.nn.functional as F

from features import HERE, WORK, adjustments, read_inputs, sha

sys.path[:0] = [str(HERE.parent / "native"), str(HERE.parent)]
from pilot import Probe, SEEDS
from train import metrics

FAMILIES = ("gr", "slm", "dnn")
FRESH = (9011, 9029, 9041, 9059, 9071)
EDITS = ("mixed", "leaf", "brand", "attributes", "description", "intervals", "same_day",
         "reverse", "graph", "combined", "no_pop", "no_title")
FILES = ["PLAN.md", "features.py", "study.py", "../native/pilot.py", "../models.py",
         "../train.py", "../protocol.py"]
STATS = json.loads((WORK.parent / "results/auxiliary.json").read_text())["patio"]


def inputs(stage):
    with np.load(WORK / f"patio_{stage}.npz") as data:
        fingerprint = hashlib.sha256(b"".join(data[k].tobytes() for k in data)).hexdigest()
        if fingerprint != STATS[stage + "_hash"]:
            raise ValueError(f"Unexpected {stage} split")
        return {k: torch.from_numpy(data[k]) for k in data}


def fit(train, family, seed):
    torch.manual_seed(seed)
    net = Probe(family, "mixed", train)
    opt = torch.optim.AdamW(net.parameters(), lr=.01)
    gen = torch.Generator().manual_seed(seed + 91253)
    losses = []
    for epoch in range(5):
        idx = torch.randperm(len(train["x"]), generator=gen)[:4096]
        total = 0.
        for ids in idx.split(256):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(train["x"][ids]), train["y"][ids])
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(ids)
        losses.append(round(total/len(idx), 8))
    return net.eval(), losses


@torch.inference_mode()
def score(logits, delta, data):
    pred = (logits + delta).masked_fill_(data["mask"], -torch.inf)
    hits = data["y"].gather(1, pred.topk(10, dim=1).indices)
    return metrics(hits.numpy(), data["y"].sum(1).numpy())


def write(path, value):
    with path.open("x", encoding="utf-8") as fp:
        json.dump(value, fp, sort_keys=True, indent=2, allow_nan=False)
        fp.write("\n")


def fingerprint():
    return {f: sha(HERE / f) for f in FILES}


def collect(stage, encoder, edits):
    catalog, groups = read_inputs()
    train, data = inputs("train"), inputs(stage)
    edges = Probe("dnn", "mixed", train).edges
    deltas = adjustments(catalog, groups, train, data["x"], stage, edges, encoder,
                         need_text="description" in edits)
    seeds = SEEDS if stage == "val" else FRESH
    results, rows = {}, []
    for family in FAMILIES:
        for seed in seeds:
            started = process_time()
            net, losses = fit(train, family, seed)
            with torch.inference_mode():
                logits = torch.cat([net(x) for x in data["x"].split(512)])
            shared = process_time()-started
            for edit in edits:
                started = process_time()
                per_user = score(logits, deltas[edit], data)
                results[family, seed, edit] = per_user
                avg = per_user.mean(axis=0)
                rows.append(dict(model=family, seed=seed, edit=edit, ndcg=round(avg[0], 10),
                                 recall=round(avg[1], 10), hit=round(avg[2], 10), losses=losses,
                                 shared_fit_and_logits_cpu=round(shared, 6),
                                 scoring_cpu=round(process_time()-started, 6)))
    return results, rows, catalog, data


def screen(out, encoder):
    values, rows, catalog, data = collect("val", encoder, EDITS)
    with (WORK.parent / "results/pilot.csv").open() as fp:
        refs = {(r["model"], int(r["seed"])): float(r["ndcg"]) for r in csv.DictReader(fp)
                if r["domain"] == "patio" and r["edit"] == "mixed"}
    diffs = [abs(values[m, s, "mixed"][:, 0].mean()-refs[m, s]) for m in FAMILIES for s in SEEDS]
    if max(diffs) > 1e-8:
        raise ValueError("Pilot mismatch")
    scores = {}
    for edit in EDITS:
        avg = np.mean([values[m, s, edit] for m in FAMILIES for s in SEEDS], axis=(0, 1))
        scores[edit] = dict(zip(("ndcg", "recall", "hit"), map(float, avg)))
    winner = max(EDITS[:-2], key=lambda e: scores[e]["ndcg"])
    with (out / "validation.jsonl").open("x") as fp:
        for row in rows:
            fp.write(json.dumps(row, sort_keys=True, separators=(",", ":"))+"\n")
    profile = {k: sum(bool(row[k]) for row in catalog) for k in ("brand", "description", "categories")}
    profile.update(users=len(data["x"]), items=len(catalog), median_history=float(data["mask"].sum(1).median()),
                   multiple_targets=int((data["y"].sum(1) > 1).sum()))
    lock = dict(selection=winner, scores=scores, sources=fingerprint(), pilot_max_error=max(diffs),
                profile=profile, validation_sha256=sha(out/"validation.jsonl"))
    write(out / "selection.json", lock)
    print(winner, {k: round(v["ndcg"], 6) for k, v in scores.items()})


def confirm(out, encoder):
    lock = json.loads((out/"selection.json").read_text())
    if lock["sources"] != fingerprint() or lock["validation_sha256"] != sha(out/"validation.jsonl"):
        raise ValueError("Validation or code changed after selection")
    winner = max(EDITS[:-2], key=lambda e: lock["scores"][e]["ndcg"])
    if winner != lock["selection"]:
        raise ValueError("Incorrect selection")
    edits = list(dict.fromkeys(["mixed", winner]))
    values, _, _, _ = collect("test", encoder, edits)
    paired = np.array([[values[m, s, winner]-values[m, s, "mixed"] for s in FRESH] for m in FAMILIES])
    diff = paired.mean(axis=(0, 1))
    rng = np.random.default_rng(2026)
    boot = np.vstack([diff[rng.integers(len(diff), size=(100, len(diff)))].mean(1) for _ in range(50)])
    observed = {}
    for edit in edits:
        observed[edit] = {m: np.mean([values[m, s, edit] for s in FRESH], axis=(0, 1)).tolist()
                          for m in FAMILIES}
        observed[edit]["mean"] = np.mean(list(observed[edit].values()), axis=0).tolist()
    report = dict(selection_sha256=sha(out/"selection.json"), users=len(diff), seeds=FRESH,
                  models=FAMILIES, metrics=["ndcg@10", "recall@10", "hit@10"], scores=observed,
                  mean_delta=diff.mean(0).tolist(), paired_user_ci95=np.quantile(boot, [.025, .975], axis=0).tolist(),
                  family_seed_wins=int((paired.mean(2)[:, :, 0] > 0).sum()))
    write(out/"confirmation.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("screen", "confirm"))
    parser.add_argument("--out", type=Path, default=HERE/"results")
    parser.add_argument("--encoder", type=Path, default=HERE.parent/".work"/"encoder")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.out.mkdir(exist_ok=True, parents=True)
    (screen if args.stage == "screen" else confirm)(args.out, args.encoder)
