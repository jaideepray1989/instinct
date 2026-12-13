"""Separate what was offered, cited by the agent and kept by validation."""
from collections import Counter
import gzip
import json

from design import ARMS, OUT, TASKS, allocation, read
from lock import ARCHIVE, PROGRAMS, validate
from review import packets, probe, start_id


def audit():
    winners = validate()
    with gzip.open(OUT/"decisions.json.gz","rt") as fp:
        reviews = json.load(fp)
    with gzip.open(ARCHIVE,"rt") as fp:
        rows = list(map(json.loads,fp))
    effects = read(OUT/"signals.json")
    counts = {k:Counter() for k in ("offered","warnings","cited","beat_incumbent","selected",
                                   "gained","proposal_wins","new_slots_beating_incumbent")}
    used = set()
    with_options = 0
    for n,meta in allocation().items():
        arm = meta["arm"]
        scores = {c:[r for r in rows if r["lab"]==n and r["cell"]==c and r["trial"]<=3]
                  for c in TASKS}
        data = packets(n,read(PROGRAMS/n/"plan1.json"),scores,effects[start_id(n)])
        for cell in TASKS:
            seq = {r["trial"]:r["ndcg"] for r in rows if r["lab"]==n and r["cell"]==cell}
            first,last = winners[n][cell]
            counts["gained"][arm] += int(seq[last]>seq[first])
            counts["proposal_wins"][arm+"/"+str(last)] += 1
            counts["new_slots_beating_incumbent"][arm] += sum(
                seq[t] is not None and seq[t]>seq[first] for t in range(4,7))
            if not data:
                continue
            p = data[cell]
            with_options += int(bool(p["candidates"]))
            counts["offered"].update(c["id"] for c in p["candidates"])
            counts["warnings"].update(c["id"] for c in p["counterevidence"])
            entry = reviews[n]["decisions"][cell]
            key,t = entry["choice"],entry["trial"]
            counts["cited"][key or "none"] += 1
            if key:
                used.add(n)
                counts["beat_incumbent"][key] += int(seq[t] is not None and seq[t]>seq[first])
                counts["selected"][key] += int(t==last)
    return dict(counts,with_options=with_options,agents_citing=len(used))


def verify_signals():
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    effects = read(OUT/"signals.json")
    totals = Counter()
    for n,meta in allocation().items():
        for wave in (1,2):
            if wave==1 and meta["arm"]==ARMS[1]:
                continue
            live = probe(PROGRAMS/n,meta["seed"],wave)
            if wave==1:
                assert live==effects[start_id(n)]
            for cell,features in live.items():
                for t,inputs in enumerate(features):
                    assert "neural" in inputs,(n,cell,wave,t)
                    totals["blind" if wave==1 else meta["arm"]] += 1
    return totals


if __name__=="__main__":
    results = dict(audit(),learned_contribution=verify_signals())
    (OUT/"usage.json").write_text(json.dumps(results,indent=2,sort_keys=True)+"\n")
    print(results)
