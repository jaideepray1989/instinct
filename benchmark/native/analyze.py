"""Audit selections and recompute all reported estimates with NumPy and the committed scores."""
import csv
import gzip
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np

OUT = Path("results")
DOMAINS = ("ml100k", "instruments", "music")
FAMILIES = ("gr", "slm", "dnn")
CELLS = list(product(DOMAINS, FAMILIES))
ARMS = ("control", "raw", "graph", "memory")
PAIRS = ((2, 0), (3, 0), (1, 0), (2, 1), (3, 1), (3, 2))
N_BOOT = 4000
RUNS = 5
NR = 5


def lines(name):
    with gzip.open(OUT / name, "rt") as fp:
        return [json.loads(s) for s in fp]


def output(name, rows):
    with (OUT / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: round(float(v), 10) if isinstance(v, (float, np.floating)) else v
                        for k, v in r.items()})


def inputs():
    lock = json.loads((OUT / "selection.json").read_text())
    for filename, expected in lock["hashes"].items():
        assert hashlib.sha256(Path(filename).read_bytes()).hexdigest() == expected, filename
    arms = {v: ARMS.index(k) for k, v in lock["ids"].items()}
    raw = lines("validation.jsonl.gz")
    val = np.full((4, RUNS, len(CELLS), 20), np.nan)
    cpu = np.zeros_like(val)
    for r in raw:
        arm, run = arms[r["lab"][0]], int(r["lab"][1:])-1
        assert ARMS[arm] == r["arm"] and run+1 == r["run"]
        k = arm, run, CELLS.index((r["domain"], r["model"])), r["trial"]-1
        assert np.isnan(val[k])
        val[k] = r["ndcg"] if r["ndcg"] is not None else -1.
        cpu[k] = r["cpu"]
    assert np.isfinite(val).all() and (val <= 1).all() and (val[..., 0] >= 0).all()
    assert np.all(val[..., 0] == val[0, ..., 0])
    for k, choices in lock["choices"].items():
        lab, d, f = k.split("/")
        series = val[arms[lab[0]], int(lab[1:])-1, CELLS.index((d, f))]
        for b, t in choices.items():
            assert int(np.argmax(series[:int(b)]))+1 == t
    return lock, arms, val, cpu


def decode(masks, counts):
    w = 1 / np.log2(np.arange(2., 12.))
    hits = ((masks[:, None] >> np.arange(10)) & 1)
    assert np.all(masks < 1024) and np.all(hits.sum(1) <= counts)
    ndcg = hits @ w / w.cumsum()[np.minimum(counts, 10)-1]
    return ndcg, hits.sum(1) / counts, hits.any(1)


def heldout(lock, arms):
    rows = lines("refits.jsonl.gz")
    seeds = sorted({r["seed"] for r in rows})
    assert len(seeds) == NR
    metrics = np.full((5, RUNS, len(CELLS), NR, 3), np.nan)
    users = {}
    for d in DOMAINS:
        block = [r for r in rows if r["domain"] == d]
        raw = np.frombuffer(gzip.decompress((OUT/f"{d}.u16.gz").read_bytes()), dtype="<u2")
        matrix = raw.reshape(1 + len(block), -1)
        assert (matrix[0] > 0).all()
        users[d] = np.full((4, RUNS, len(FAMILIES), NR, len(matrix[0])), np.nan)
        for row, mask in zip(block, matrix[1:], strict=True):
            lab = row["lab"]
            f = row["model"]
            j = FAMILIES.index(f)
            s = seeds.index(row["seed"])
            c = CELLS.index((d, f))
            ndcg, recall, hit = decode(mask, matrix[0])
            m = np.array([ndcg.mean(), recall.mean(), hit.mean()])
            np.testing.assert_allclose(m, [row[k] for k in ("ndcg", "recall", "hit")], atol=1e-9, rtol=0)
            if lab == "starter":
                assert row["trial"] == 1
                metrics[4, :, c, s] = m
                continue
            a, r = arms[lab[0]], int(lab[1:])-1
            assert row["trial"] == lock["choices"][f"{lab}/{d}/{f}"]["20"]
            assert np.isnan(metrics[a, r, c, s, 0])
            metrics[a, r, c, s] = m
            users[d][a, r, j, s] = ndcg
    assert np.isfinite(metrics).all()
    return metrics, users


def search(val, cpu):
    curve = np.maximum.accumulate(val, axis=-1)
    start = curve[0, ..., 0]
    target = start + .90 * (curve[..., -1].max(axis=0)-start)
    steps = (curve < target[None, ..., None]).sum(axis=-1)+1
    # Diagnostic only. Use the smallest observed total CPU budget per paired cell.
    common = cpu.sum(axis=-1).min(axis=0)
    eligible = cpu.cumsum(axis=-1) <= common[None, ..., None] + 1e-7
    assert eligible[..., 0].all()
    out = dict(aubc=curve.mean(-1), best=curve[..., -1], reach90=(steps <= 20).astype(float),
               trials90=steps.astype(float), failures=(val < 0).sum(-1).astype(float),
               cpu=cpu.sum(-1), same_cpu_val=(curve * eligible).max(-1),
               winner=(val.argmax(-1)+1).astype(float))
    for b in (5, 10, 15):
        out[f"val{b}"] = curve[..., b-1]
    output("curves.csv", [dict(arm=a, trial=t+1, mean_best=curve[i, ..., t].mean(),
                               reach90=np.mean(steps[i] <= t+1))
                          for i, a in enumerate(ARMS) for t in range(20)])
    return out


def groups():
    return [("all", "all", list(range(len(CELLS))))] + [
        (d, f, [c for c, (dd, ff) in enumerate(CELLS) if d in ("all", dd) and f in ("all", ff)])
        for d, f in [(d, "all") for d in DOMAINS] + [("all", f) for f in FAMILIES] + CELLS]


def summaries(measures, test):
    rows = []
    pairs = []
    for d, f, ids in groups():
        for i, a in enumerate((*ARMS, "starter")):
            vals = {k: v[i][:, ids].mean() if i < len(ARMS) else "" for k, v in measures.items()}
            point = test[i][:, ids].mean((0, 1, 2))
            rows.append(dict(domain=d, model=f, arm=a, ndcg=point[0], recall=point[1], hit=point[2], **vals))
    for i, a in enumerate(ARMS):
        for r in range(RUNS):
            for c, (d, f) in enumerate(CELLS):
                point = test[i, r, c].mean(0)
                pairs.append(dict(domain=d, model=f, arm=a, run=r+1,
                                  ndcg=point[0], recall=point[1], hit=point[2],
                                  **{k: v[i, r, c] for k, v in measures.items()}))
    output("summary.csv", rows)
    output("task_runs.csv", pairs)


def sign_flip(diff):
    # All possible paired arm swaps on a whole run. Nine cells share one coding session.
    signs = np.array(list(product([-1., 1.], repeat=RUNS)))
    return np.mean(np.abs(signs @ diff) >= abs(diff.sum())-1e-13)


def weights(rng, n):
    return rng.multinomial(n, np.full(n, 1./n), size=N_BOOT) / n


def infer(measures, test, users):
    rng = np.random.default_rng(561349)
    wr, ws = weights(rng, RUNS), weights(rng, NR)
    draws = np.empty((N_BOOT, 4, len(CELLS)))
    for d in DOMAINS:
        x = users[d]
        wu = weights(rng, x.shape[-1])
        for j, f in enumerate(FAMILIES):
            pred = (wu @ x[:, :, j].reshape(-1, x.shape[-1]).T).reshape(N_BOOT, 4, RUNS, NR)
            draws[:, :, CELLS.index((d, f))] = np.einsum("bars,br,bs->ba", pred, wr, ws)
    rows, contrasts, omit = [], [], []
    points = dict(ndcg=test[:4, :, :, :, 0].mean(-1),
                  **{k: measures[k] for k in ("aubc", "best", "trials90", "reach90", "same_cpu_val")})
    for i, j in PAIRS:
        tag = f"{ARMS[i]}-{ARMS[j]}"
        for field, data in points.items():
            delta = data[i]-data[j]
            for d, f, ids in groups():
                effects = delta[:, ids].mean(1)
                samples = ((draws[:, i]-draws[:, j])[:, ids].mean(-1)
                           if field == "ndcg" else wr @ effects)
                lo, hi = np.quantile(samples, [.025, .975])
                base = data[j][:, ids].mean()
                rows.append(dict(domain=d, model=f, contrast=tag, metric=field,
                                 absolute=effects.mean(), relative_pct=100*effects.mean()/base if base else "",
                                 lo=lo, hi=hi, runs_won=int(np.sum(effects < 0 if field == "trials90"
                                                                  else effects > 0)),
                                 paired_p=sign_flip(effects)))
                if d == f == "all":
                    contrasts.append(dict(contrast=tag, metric=field,
                                          **{f"run{r+1}": v for r, v in enumerate(effects)}))
            for d in DOMAINS:
                keep = [c for c, (dd, _) in enumerate(CELLS) if d != dd]
                omit.append(dict(contrast=tag, metric=field, excluded=d, delta=delta[:, keep].mean()))
    output("paired.csv", rows)
    output("run_effects.csv", contrasts)
    output("leave_one_out.csv", omit)


def main():
    lock, arms, val, cpu = inputs()
    measures = search(val, cpu)
    test, users = heldout(lock, arms)
    summaries(measures, test)
    infer(measures, test, users)
    print("Verified all scores and selections.")
    print("\n".join((OUT/"summary.csv").read_text().splitlines()[:6]))


if __name__ == "__main__":
    main()
