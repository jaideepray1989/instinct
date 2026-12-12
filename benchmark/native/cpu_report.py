"""Rebuild the time-matched counterfactual from primary and changed test ranks."""
import gzip
import json
import numpy as np
from analyze import (inputs, heldout, decode, weights, lines, sign_flip, output, PAIRS,
                     OUT, DOMAINS, FAMILIES, ARMS, CELLS, RUNS, NR, N_BOOT)
from cpu_select import cutoffs


def main():
    lock, codes, _, _ = inputs()
    selections = json.loads((OUT/"cpu_selection.json").read_text())
    assert cutoffs() == selections
    metrics, users = heldout(lock, codes)
    primary = lines("refits.jsonl.gz")
    seeds = sorted({r["seed"] for r in primary})
    counts = {}
    for d in DOMAINS:
        mask = np.frombuffer(gzip.decompress((OUT/f"{d}.u16.gz").read_bytes()), dtype="<u2")
        counts[d] = mask[:users[d].shape[-1]]
    stream = np.frombuffer(gzip.decompress((OUT/"cpu_hits.u16.gz").read_bytes()), dtype="<u2")
    cursor, seen = 0, set()
    for row in lines("cpu_refits.jsonl.gz"):
        d, m, lab = row["domain"], row["model"], row["lab"]
        a, r = codes[lab[0]], int(lab[1:])-1
        k = f"{lab}/{d}/{m}"
        assert selections[k]["changed"] and selections[k]["trial"] == row["trial"]
        s = seeds.index(row["seed"])
        assert (k, s) not in seen
        seen.add((k, s))
        end = cursor + len(counts[d])
        ndcg, recall, hit = decode(stream[cursor:end], counts[d])
        cursor = end
        y = [ndcg.mean(), recall.mean(), hit.mean()]
        np.testing.assert_allclose(y, [row[v] for v in ("ndcg","recall","hit")], atol=1e-9, rtol=0)
        users[d][a, r, FAMILIES.index(m), s] = ndcg
        metrics[a,r,CELLS.index((d,m)),s] = y
    assert cursor == len(stream)
    assert len(seen) == sum(p["changed"] for p in selections.values())*NR
    out = []
    for a, arm in enumerate(ARMS):
        subset = [p for k, p in selections.items() if codes[k[0]] == a]
        score = metrics[a].mean((0,1,2))
        out.append(dict(arm=arm, slots=np.mean([p["slots"] for p in subset]),
                        max_seconds=np.mean([p["seconds"] for p in subset]),
                        used_seconds=np.mean([p["used"] for p in subset]),
                        changed=sum(p["changed"] for p in subset),
                        ndcg=score[0], recall=score[1], hit=score[2]))
    output("cpu_summary.csv", out)
    rng = np.random.default_rng(561349)
    wr, wf = weights(rng, RUNS), weights(rng, NR)
    boot = np.zeros((N_BOOT, 4))
    for d in DOMAINS:
        y = users[d].mean(2)
        wu = weights(rng, y.shape[-1])
        z = (wu @ y.reshape(-1, y.shape[-1]).T).reshape(N_BOOT, 4, RUNS, NR)
        boot += np.einsum("bars,br,bs->ba", z,wr,wf)/len(DOMAINS)
    pairs = []
    for i,j in PAIRS:
        by_run = (metrics[i,...,0]-metrics[j,...,0]).mean((1,2))
        lo, hi = np.quantile(boot[:,i]-boot[:,j], [.025, .975])
        pairs.append(dict(contrast=ARMS[i]+"-"+ARMS[j], delta=by_run.mean(),
                          relative_pct=100*by_run.mean()/out[j]["ndcg"], lo=lo, hi=hi,
                          wins=int((by_run>0).sum()), p=sign_flip(by_run)))
    output("cpu_paired.csv", pairs)
    print((OUT/"cpu_summary.csv").read_text())
    print((OUT/"cpu_paired.csv").read_text())


if __name__ == "__main__":
    main()
