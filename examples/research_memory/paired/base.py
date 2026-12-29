"""Operator-only setup. Write task packets from public starter and stalled sessions."""

import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from benchmark.autoresearch import engine, judge, participant, plateau, study

ROOT = Path(__file__).resolve().parent


def read(p):
    return json.loads((ROOT / p).read_text())


def write(p, x):
    p = ROOT / p
    if p.exists():
        if read(p) != x:
            raise ValueError(f"Changed {p}")
        return
    p.parent.mkdir(exist_ok=True, parents=True)
    f = p.with_suffix(".partial")
    f.write_text(json.dumps(x, ensure_ascii=False, allow_nan=False, indent=1))
    f.replace(p)


def names():
    with (ROOT / "kb/roster.csv").open() as f:
        tasks = sorted(
            r["task"]
            for r in csv.DictReader(f)
            if r["suite"] in ("plateau", "interactions")
        )
    return {
        k + str(i).zfill(2): t
        for s, k in [("plateau", "P"), ("interactions", "I")]
        for i, t in enumerate([t for t in tasks if t.startswith(s + ".")], 1)
    }


IDS = names()


def code(t, cfg):
    return "".join(str(opts.index(cfg[k]) + 1) for k, opts in t.choices.items())


def history(t, rows):
    return [
        [
            code(t, x["candidate"]["config"]),
            *[round(s["score"], 6) for s in x["validation"]["fits"]],
            x["validation"]["parameters"] + x["validation"]["buffers"],
            bool(x["eligible"]),
        ]
        for x in rows
    ]


def initial(k):
    t = engine.TASKS[IDS[k]]
    p = Path("public") / "start" / (k + ".json")
    if (ROOT / p).exists():
        return read(p)
    r = plateau.resume(t) if t.suite == "plateau" else study.new_session(t)
    assert all("validation" in u for u in r["trials"]), r
    write(p, r)
    return r


def packet(k):
    t = engine.TASKS[IDS[k]]
    r = initial(k)
    item = {
        "family": t.family,
        "task": t.problem,
        "metric": t.metric,
        "track": t.track,
        "steps": t.steps,
        "axes": list(t.choices.items()),
        "history": history(t, r["trials"]),
        "leader": study.best_trial(t, r["trials"])["trial"],
    }
    if k[0] == "I":
        src = participant.starter(t)
        write("public/code/" + k + ".json", {"source": src})
    return item


if __name__ == "__main__":
    if sys.argv[1] == "setup":
        with ProcessPoolExecutor(3) as pool:
            tasks = dict(zip(IDS, pool.map(packet, IDS), strict=True))
        write("public/tasks.json", tasks)
        print("published", len(tasks))
    elif sys.argv[1] == "private":
        packs = []
        for draw in (1, 2, 3):
            p = ROOT / "private" / str(draw)
            packs.append(
                study.digest(read(p / "manifest.json"))
                if p.exists()
                else judge.provision(p, [engine.TASKS[x] for x in IDS.values()])
            )
        for t in IDS.values():
            rows = [read(f"private/{d}/manifest.json")[t] for d in (1, 2, 3)]
            assert (
                len({s for r in rows for s in r["seeds"]}) == 9
                and len({r["seed"] for r in rows}) == 3
            )
        write("panels.json", packs)
        print("verified", len(packs))
