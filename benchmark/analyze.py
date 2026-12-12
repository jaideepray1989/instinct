"""Reconstruct every headline score using only the published results and NumPy."""
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from protocol import (ARMS, BUDGETS, DATA, EDITS, EPOCHS, MODELS, PATH_SEEDS,
                      PRIMARY, REFIT_SEEDS, VALID_SEEDS)

OUT = Path("results")
P, F = len(PATH_SEEDS), len(REFIT_SEEDS)
N_BOOT = 4000
CELLS = list(product(DATA, MODELS))
REFERENCES = ("start", "popular", "exhaustive")
METRICS = ["ndcg", "recall", "hit"]


def read(name):
    path = OUT / name
    with (gzip.open(path, "rt") if name.endswith(".gz") else path.open()) as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (OUT / name).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(float(v), 10) if isinstance(v, (float, np.floating)) else v
                             for k, v in row.items()})


def decode(masks, n):
    positions = np.arange(10)
    hit = (np.array(masks)[:, None] >> positions) & 1
    assert (hit.sum(1) <= n).all() and min(n) > 0
    w = 1. / np.log2(positions + 2.)
    gain = (hit @ w) / w.cumsum()[np.minimum(n, 10)-1]
    return np.column_stack((gain, hit.sum(1)/n, hit.any(1)))


def load():
    lock = json.loads((OUT / "lock.json").read_text())
    for filename, sha in lock["hashes"].items():
        assert hashlib.sha256(Path(filename).read_bytes()).hexdigest() == sha, filename
    val = np.empty((len(CELLS), 32, len(VALID_SEEDS)))
    val.fill(np.nan)
    for row in read("validation.csv"):
        c = CELLS.index((row["domain"], row["model"]))
        val[c, int(row["recipe"]), VALID_SEEDS.index(int(row["seed"]))] = float(row[f"val_{EPOCHS}"])
    assert np.isfinite(val).all()
    val = val.mean(2)
    chosen = np.full((len(CELLS), len(ARMS), P, max(BUDGETS)), -1)
    for r in read("paths.csv.gz"):
        c = CELLS.index((r["domain"], r["model"]))
        a, p, b = ARMS.index(r["arm"]), PATH_SEEDS.index(int(r["path_seed"])), int(r["trial"])-1
        assert chosen[c, a, p, b] == -1
        chosen[c, a, p, b] = int(r["recipe"])
        seq = chosen[c, a, p, :b+1]
        assert len(set(seq)) == len(seq) and seq[0] == 0
        assert int(r["winner"]) == seq[val[c, seq].argmax()]
        assert abs(float(r["best"]) - val[c, seq].max()) < 1e-10
    assert chosen.min() >= 0
    scores, epochs, users, popularity = {}, {}, {}, {}
    refs = read("refit.csv")
    assert len(refs) == sum(map(len, lock["finalists"].values())) * F
    for d in DATA:
        with gzip.open(OUT / f"hits-{d}.json.gz", "rt") as f:
            info = json.load(f)
        counts = np.array(info["counts"])
        popularity[d] = decode(info["popularity"], counts).mean(0)
        for row in refs:
            if row["domain"] != d:
                continue
            c, r, s = CELLS.index((d, row["model"])), int(row["recipe"]), int(row["seed"])
            assert r in lock["finalists"][f"{d}/{row['model']}"] and s in REFIT_SEEDS
            x = decode(info[f"{row['model']}-{r}-{s}"], counts)
            observed = [float(row[k]) for k in METRICS]
            np.testing.assert_allclose(x.mean(0), observed, atol=1e-9, rtol=0)
            assert (c, r, s) not in scores
            scores[c, r, s] = x.mean(0)
            users[c, r, s] = x[:, 0].copy()
            epochs[c, r, s] = [float(row[f"val_{i+1}"]) for i in range(EPOCHS)]
    return val, chosen, scores, epochs, users, popularity


def summarize(val, chosen, scores, epochs, popular):
    results, paths, traces, learning, policies = [], {}, [], [], []
    priors = json.loads((OUT / "priors.json").read_text())
    for c, (d, m) in enumerate(CELLS):
        initial, upper = val[c, 0], val[c].max()
        threshold = initial + .9*(upper - initial)
        for j, edit in enumerate(EDITS[m]):
            on = (np.arange(32) >> j) & 1
            probs = {a: priors[f"{d}/{m}/{a}"]["first_move"][j] for a in ARMS[:3]}
            policies.append(dict(domain=d, model=m, bit=j, change=edit, **probs,
                                 single_gain=val[c, 2**j] - initial,
                                 factorial_effect=val[c, on == 1].mean()-val[c, on == 0].mean()))
        for a, arm in enumerate(ARMS):
            curve = np.maximum.accumulate(val[c, chosen[c, a]], axis=1)
            for j, value in enumerate(curve.mean(0)):
                traces.append(dict(domain=d, model=m, arm=arm, trial=j+1, best_val=value,
                                   reach90=np.mean(curve[:, j] >= threshold)))
            for budget in BUDGETS:
                sequence = chosen[c, a, :, :budget]
                winner = sequence[np.arange(P), val[c, sequence].argmax(1)]
                best = curve[:, :budget]
                counts = (best < threshold).sum(1) + 1
                y = np.array([[scores[c, r, s] for s in REFIT_SEEDS] for r in winner])
                v = np.array([[epochs[c, r, s] for s in REFIT_SEEDS] for r in winner])
                paths[c, arm, budget] = dict(winner=winner, test=y, aubc=best.mean(1),
                                             best=best[:, -1], reach90=counts <= budget, cost90=counts)
                results.append(dict(domain=d, model=m, arm=arm, budget=budget,
                                    aubc=best.mean(), best=best[:, -1].mean(),
                                    reach90=np.mean(counts <= budget), cost90=counts.mean(),
                                    regret=upper-best[:, -1].mean(),
                                    **dict(zip(METRICS, y.mean((0, 1))))))
                if budget == PRIMARY:
                    for j, vj in enumerate(v.mean((0, 1))):
                        learning.append(dict(domain=d, model=m, arm=arm, epoch=j+1, val=vj))
        for ref in REFERENCES:
            i = int(val[c].argmax()) if ref == "exhaustive" else 0
            out = (popular[d] if ref == "popular" else
                   np.mean([scores[c, i, s] for s in REFIT_SEEDS], axis=0))
            results.append(dict(domain=d, model=m, arm=ref, budget=0 if ref == "popular" else
                                (1 if ref == "start" else 32), aubc="", best="" if ref == "popular"
                                else val[c, i], reach90="", cost90="", regret="",
                                **dict(zip(METRICS, out))))
    write("cells.csv", results)
    write("search_curve.csv", traces)
    write("training_curve.csv", learning)
    write("edits.csv", policies)
    groups = defaultdict(list)
    for row in results:
        groups[row["arm"], row["budget"]].append(row)
    avg = []
    for (arm, budget), rows in groups.items():
        agg = {k: np.mean([r[k] for r in rows]) if rows[0][k] != "" else ""
               for k in ("aubc", "best", "reach90", "cost90", "regret", *METRICS)}
        avg.append(dict(arm=arm, budget=budget, **agg))
    write("aggregate.csv", avg)
    return paths


def resample(rng, n):
    return rng.multinomial(n, np.full(n, 1/n), size=N_BOOT) / n


def uncertainty(paths, users):
    # Resample path and training seed indices as crossed factors. Each dataset has
    # one common user sample across all its models, recipes, seeds and methods.
    rng = np.random.default_rng(7801)
    wp, wf = resample(rng, P), resample(rng, F)
    draws, point, rows = {}, {}, []
    for d in DATA:
        n = len(users[CELLS.index((d, "gr")), 0, REFIT_SEEDS[0]])
        wu = resample(rng, n)
        for m in MODELS:
            c = CELLS.index((d, m))
            for other in ("no_kb", "placebo"):
                left, right = (paths[c, a, PRIMARY] for a in ("kb", other))
                for field in ("aubc", "best", "reach90", "cost90", "ndcg"):
                    key = (c, other, field)
                    if field != "ndcg":
                        diff = left[field].astype(float) - right[field].astype(float)
                        draw = wp @ diff
                    else:
                        diff = left["test"][:, :, 0] - right["test"][:, :, 0]
                        draw = np.zeros(N_BOOT)
                        distinct = set(left["winner"]) | set(right["winner"])
                        for recipe in sorted(distinct):
                            coeff = ((left["winner"] == recipe).astype(float)
                                     - (right["winner"] == recipe).astype(float))
                            if not coeff.any():
                                continue
                            user_values = np.column_stack([users[c, recipe, s] for s in REFIT_SEEDS])
                            draw += ((wu @ user_values) * (wp @ coeff)[:, None] * wf).sum(1)
                        assert np.isclose(diff.mean(), np.mean([
                            np.mean(users[c, l, s] - users[c, r, s])
                            for l, r in zip(left["winner"], right["winner"]) for s in REFIT_SEEDS]))
                    draws[key], point[key] = draw, diff.mean()
    cases = [("all", "all")] + [(d, "all") for d in DATA] + [("all", m) for m in MODELS] + CELLS
    for d, m in cases:
        group = [i for i, (dd, mm) in enumerate(CELLS) if d in ("all", dd) and m in ("all", mm)]
        for other in ("no_kb", "placebo"):
            for field in ("aubc", "best", "reach90", "cost90", "ndcg"):
                draw = np.mean([draws[c, other, field] for c in group], 0)
                effect = np.mean([point[c, other, field] for c in group])
                low, high = np.percentile(draw, [2.5, 97.5])
                rows.append(dict(domain=d, model=m, contrast=f"kb-{other}", metric=field,
                                 delta=effect, lo=low, hi=high))
    write("paired.csv", rows)
    # Leave out each dataset once to check the direction of the estimate.
    leave = []
    for d in DATA:
        for field in ("aubc", "ndcg"):
            values = [point[c, "no_kb", field] for c, (dd, m) in enumerate(CELLS) if d != dd]
            leave.append(dict(excluded=d, metric=field, delta=np.mean(values)))
    write("leave_one_out.csv", leave)


def extra():
    raw = read("sensitivity.csv.gz")
    assert [(r["domain"], r["model"], int(r["path_seed"])) for r in raw] == [
        (d, m, i) for d, m in CELLS for i in range(10000, 10512)]
    rows = []
    for metric in ("aubc", "best"):
        for other in ("no_kb", "placebo"):
            values = {a: np.array([float(r[f"{a}_{metric}"]) for r in raw]).reshape(len(CELLS), -1)
                      for a in ["kb", other]}
            for d, m in [("all", "all")] + CELLS:
                idx = slice(None) if d == "all" else CELLS.index((d, m))
                y, x = values["kb"][idx], values[other][idx]
                effects = (y-x).reshape(-1, 512).mean(0)
                rows.append(dict(domain=d, model=m, contrast=f"kb-{other}", metric=metric,
                                 kb=y.mean(), baseline=x.mean(), delta=effects.mean(),
                                 simulation_se=effects.std(ddof=1) / np.sqrt(len(effects))))
    write("sensitivity_summary.csv", rows)


def main():
    val, chosen, scores, epochs, users, popular = load()
    paths = summarize(val, chosen, scores, epochs, popular)
    uncertainty(paths, users)
    extra()
    for b in BUDGETS:
        paired = [(paths[c, "kb", b], paths[c, "no_kb", b]) for c in range(len(CELLS))]
        same = np.mean([l["winner"] == r["winner"] for l, r in paired])
        print(f"Same winner with and without KB at {b} trials: {same:.1%}")
    print((OUT / "aggregate.csv").read_text())


if __name__ == "__main__":
    main()
