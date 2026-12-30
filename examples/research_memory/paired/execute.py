"""Train only registered Instinct edits. The scorer is unreachable until the lock audit passes."""

import itertools
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from functools import partial
from unittest.mock import patch

import torch
from benchmark.autoresearch import plateau, reference, research

from adapters import ARMS, DRAWS, Interactions, Plateau, digest, freeze
from base import IDS, ROOT, code, engine, initial, judge, read, study, write

P = [k for k in IDS if k[0] == "P"]
I = [k for k in IDS if k[0] == "I"]
JOBS = [a + d for d in DRAWS for a in ARMS]
ORIGINAL = engine.evaluate


def cache(scope, task, candidate, seeds, evaluation):
    """Only share exact matches for the same study protocol, task and panel."""
    tag = study.digest([study.fingerprint(task), candidate, list(seeds), scope])
    p = (
        ("cache/" if scope == "val" else "private/cache/")
        + task.id
        + "/"
        + tag
        + ".json"
    )
    if not (ROOT / p).exists():
        write(p, ORIGINAL(task, candidate, seeds, evaluation))
    return read(p)


def configuration(t, c):
    if not c.isdigit() or "0" in c:
        raise ValueError("Bad menu index")
    return {
        name: options[int(d) - 1]
        for (name, options), d in zip(t.choices.items(), c, strict=True)
    }


def attempt(t, run, options):
    with patch.object(study, "evaluate", partial(cache, "val")):
        for c, h in options:
            row = study.attempt(run, {"config": configuration(t, c)}, h)
            if "error" in row:
                raise RuntimeError((t.id, c, row["error"]))
    return run


def warm(k):
    t = engine.TASKS[IDS[k]]
    for d in DRAWS:
        draft = read("decisions/draft" + d + ".json")
        attempt(t, initial(k), draft[k][:2])
    return k


def start():
    freeze()
    # All 336 commitments are made before any factorial edit.
    manifest = {}
    for j, k in itertools.product(JOBS, I):
        r = Interactions.predict(j, k)
        write(f"predictions/{j}/{k}.json", r)
        manifest[j + k] = study.digest(r)
    write("preedit.json", manifest)


def lock(j, k, run):
    study.lock(run)
    study.check_lock(run)
    write(f"locks/{j}/{k}.json", run)


def factorial(k):
    t = engine.TASKS[IDS[k]]
    saved = read("preedit.json")
    assert len(saved) == 336
    for j in JOBS:
        r = read(f"predictions/{j}/{k}.json")
        assert study.digest(r) == saved[j + k]
        lock(j, k, attempt(t, r, Interactions.schedule(t)))
    return k


def first(k):
    t = engine.TASKS[IDS[k]]
    for j in JOBS:
        r = attempt(t, *Plateau.first(j, k))
        write(f"first/{j}/{k}.json", r)
    return k


def feedback():
    for d in DRAWS:
        request = {}
        index = {}
        for k in P:
            t = engine.TASKS[IDS[k]]
            for a in ARMS:
                j = a + d
                r = read(f"first/{j}/{k}.json")
                state = Plateau.feedback(t, r)
                u = k + "-" + digest([k, d, state])[:6]
                request[u] = dict(read("public/tasks.json")[k], **state)
                index[j + k] = u
        write(f"packets/last{d}.json", dict(sorted(request.items())))
        write(f"mapping/last{d}.json", index)
        print(d, len(request), "distinct histories")


def last(k):
    t = engine.TASKS[IDS[k]]
    for d in DRAWS:
        table = read("mapping/last" + d + ".json")
        questions = read("packets/last" + d + ".json")
        response = read("decisions/last" + d + ".json")
        assert set(questions) == set(response)
        for a in ARMS:
            j = a + d
            u = table[j + k]
            r = read(f"first/{j}/{k}.json")
            lock(j, k, attempt(t, r, Plateau.last(t, questions[u], response[u])))
    return k


def audit():
    saved = read("preedit.json")
    choices = read("choices.json")
    attest = {}
    edits = 0
    for j, k in itertools.product(JOBS, IDS):
        r = read(f"locks/{j}/{k}.json")
        t = study.check_lock(r)
        assert t.id == IDS[k] and not r["lock"]["invalid"]
        if k in P:
            plateau.check_prefix(r)
            assert len(r["trials"]) == 8
            assert code(t, r["trials"][5]["candidate"]["config"]) == choices[j][k][0][0]
            assert (
                code(t, r["trials"][4]["candidate"]["config"])
                == read("decisions/draft" + j[-1] + ".json")[k][0][0]
            )
            edits += 4
        else:
            assert len(r["trials"]) == 4
            assert list(research.arms(t, r)) == list(research.ARMS)
            assert study.digest(Interactions.predict(j, k)) == saved[j + k]
            assert r["prediction"] == Interactions.predict(j, k)["prediction"]
            edits += 3
        attest[j + k] = r["commitment"]
    assert edits == 2016 and len(attest) == 588
    write("commitments.json", attest)
    write("seal.json", study.digest([attest, read("panels.json"), choices, saved]))
    print("Verified", len(attest), "locks and", edits, "edits.", flush=True)


def score(job):
    k, d = job
    panel = read("panels.json")[int(d) - 1]
    with ExitStack() as ctx:
        for module in [judge, reference, engine]:
            ctx.enter_context(patch.object(module, "evaluate", partial(cache, panel)))
        for a in ARMS:
            j = a + d
            r = read(f"locks/{j}/{k}.json")
            assert read("commitments.json")[j + k] == r["commitment"]
            out = judge.score(r, ROOT / "private" / d)
            assert out["pack"] == panel and out["commitment"] == r["commitment"]
            write(f"results/{j}/{k}.json", out)
    return k + d


def parallel(op, inputs):
    begin = time.monotonic()
    with ProcessPoolExecutor(int(os.getenv("WORKERS", "4"))) as pool:
        for i, k in enumerate(pool.map(op, inputs), 1):
            print(op.__name__, i, k, round(time.monotonic() - begin, 1), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    phase = sys.argv[1]
    if phase == "warm":
        parallel(warm, P)
    elif phase == "start":
        start()
        parallel(first, P)
        feedback()
        parallel(factorial, I)
    elif phase == "last":
        parallel(last, P)
    elif phase == "audit":
        audit()
    elif phase == "score":
        assert (ROOT / "seal.json").exists()
        audit()
        parallel(score, itertools.product(IDS, DRAWS))
    else:
        raise ValueError(phase)
