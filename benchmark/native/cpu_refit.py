"""Only train the models that changed under the CPU cutoff. Keep primary hits intact."""
import gzip
import json
import multiprocessing as mp

from cpu_select import cutoffs
from refit import OUT, REFITS, init, check, select, evaluate_one


def one(job):
    lab, d, f, t, seed = job
    code = select(lab, t)
    row, hits = evaluate_one(code, d, f, seed, t, split="test", limit=False)
    return dict(lab=lab, **row), hits.tobytes()


if __name__ == "__main__":
    init()
    check()
    selections = json.loads((OUT/"cpu_selection.json").read_text())
    assert selections == cutoffs()
    jobs = [(*k.split("/"), p["trial"], s) for k, p in selections.items() if p["changed"] for s in REFITS]
    rows = []
    with mp.get_context("fork").Pool(8, maxtasksperchild=50) as pool:
        for result in pool.imap_unordered(one, jobs, chunksize=1):
            rows.append(result)
            if len(rows) % 50 == 0:
                print(len(rows), flush=True)
    rows.sort(key=lambda t: (t[0]["lab"], t[0]["domain"], t[0]["model"], t[0]["seed"]))
    scores = "".join(json.dumps(r, separators=(",", ":"))+"\n" for r, hits in rows)
    (OUT/"cpu_refits.jsonl.gz").write_bytes(gzip.compress(scores.encode(), mtime=0))
    (OUT/"cpu_hits.u16.gz").write_bytes(gzip.compress(b"".join(hits for r, hits in rows), mtime=0))
    print(len(rows), "refitted")
