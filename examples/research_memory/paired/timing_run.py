"""Execute and audit the paired delayed-rank study. Never export private seeds or examples."""

import sys
from contextlib import ExitStack
from itertools import product
from pathlib import Path
from unittest.mock import patch

from benchmark.autoresearch import plateau, reference

from base import IDS, ROOT, code, engine, judge, read, study, write
from execute import configuration, parallel
from timing import DIR, DRAWS, KEYS, decisions, prepare

WORK = DIR / "work"
ARMS = "ADL"
ROUNDS = ("original", "fresh")
ORIGINAL = engine.evaluate


def panels(original, fresh):
    old = read("panels.json")
    new = []
    verified = []
    tasks = [engine.TASKS[IDS[k]] for k in KEYS]
    for d in DRAWS:
        a = original / d
        b = fresh / d
        if not b.exists():
            judge.provision(b, tasks)
        assert study.digest(read(a / "manifest.json")) == old[int(d) - 1]
        new.append(study.digest(read(b / "manifest.json")))
        for folder in [a, b]:
            m = read(folder / "manifest.json")
            for t in tasks:
                assert len(judge.private_data(t, folder)[1]) == 3
            verified.append(m)
    for t in tasks:
        records = [m[t.id] for m in verified]
        assert len({u["seed"] for u in records}) == 6
        assert len({s for u in records for s in u["seeds"]}) == 18
    return {"original": old, "fresh": new}


def freeze():
    data = {d: decisions(d) for d in DRAWS}
    votes = [read(DIR / f"votes/{d}.json") for d in DRAWS]
    return {
        "choices": data,
        "binding": study.digest([read(DIR / "bindings.json"), votes, data]),
    }


def delayed(k, d, plan, validation=None):
    plain = read(f"locks/A{d}/{k}.json")
    task = study.check_lock(plain)
    assert task.id == IDS[k]
    (c, h), origin = plan
    if origin == "backup":
        assert configuration(task, c) == plain["trials"][7]["candidate"]["config"]
        assert h == plain["trials"][7]["hypothesis"]
        return plain
    run = {f: v for f, v in plain.items() if f not in ("commitment", "lock")}
    run["trials"] = plain["trials"][:7]
    with ExitStack() as ctx:
        if validation is not None:
            assert [f["seed"] for f in validation["fits"]] == list(engine.VALIDATION)
            ctx.enter_context(patch.object(study, "evaluate", return_value=validation))
        result = study.attempt(run, {"config": configuration(task, c)}, h)
    assert "error" not in result, result.get("error")
    study.lock(run)
    assert run["trials"][:7] == plain["trials"][:7]
    return run


def fit(k):
    f = read(WORK / "frozen.json")["choices"]
    for d in DRAWS:
        path = WORK / f"L{d}/{k}.json"
        if not (ROOT / path).exists():
            write(path, delayed(k, d, f[d][k]))
    return k


def run_for(a, d, k):
    return read((WORK if a == "L" else Path("locks")) / f"{a}{d}/{k}.json")


def seal(frozen, packs):
    recorded = read("commitments.json")
    commitments = {}
    changed = {}
    for d, k in product(DRAWS, KEYS):
        for a in ARMS:
            run = run_for(a, d, k)
            assert study.check_lock(run).id == IDS[k]
            plateau.check_prefix(run)
            assert run["lock"]["trials_used"] == len(run["trials"]) == 8
            assert not run["lock"]["invalid"]
            assert run["lock"]["selected"] == run["lock"]["validation_best"]
            if a == "L":
                x = frozen["choices"][d][k]
                if x[1] != "backup":
                    changed[d + k] = run["trials"][-1]["validation"]
                assert delayed(k, d, x, changed.get(d + k)) == run
            else:
                assert run["commitment"] == recorded[a + d + k]
            commitments[a + d + k] = run["commitment"]
    assert len(commitments) == 189
    return {
        "binding": frozen["binding"],
        "panels": packs,
        "commitments": commitments,
        "changed_validation": changed,
    }


def rescore(job):
    panel, folder, d, k = job
    lock = read(DIR / "locks.json")
    refits = {}

    def cached(task, candidate, seeds, evaluation):
        # A job is a single task and single verified panel, shared by three arms.
        assert task.id == IDS[k]
        key = (tuple(seeds), study.digest(candidate))
        if key not in refits:
            refits[key] = ORIGINAL(task, candidate, seeds, evaluation)
        return refits[key]

    path = WORK / f"{panel}/{d}{k}.json"
    if (ROOT / path).exists():
        prior = read(path)
        assert set(prior) == set(ARMS)
        for a, report in prior.items():
            assert report["commitment"] == lock["commitments"][a + d + k]
            assert report["pack"] == lock["panels"][panel][int(d) - 1]
            assert report["task"] == IDS[k]
        return panel + d + k
    reports = {}
    with ExitStack() as ctx:
        for mod in (engine, judge, reference):
            ctx.enter_context(patch.object(mod, "evaluate", cached))
        for a in ARMS:
            run = run_for(a, d, k)
            assert run["commitment"] == lock["commitments"][a + d + k]
            report = judge.score(run, folder / d)
            assert report["pack"] == lock["panels"][panel][int(d) - 1]
            if panel == "original" and a != "L":
                source = read(f"results/{a}{d}/{k}.json")
                assert all(
                    report[key] == v
                    for key, v in source.items()
                    if key != "refit_cpu_seconds"
                ), (a, d, k)
            reports[a] = report
    write(path, reports)
    return panel + d + k


def measurements():
    # Store each trained architecture once per task and panel, irrespective of its role.
    records = {}
    for panel, d, k in product(ROUNDS, DRAWS, KEYS):
        scores = {}
        t = engine.TASKS[IDS[k]]
        reports = read(WORK / f"{panel}/{d}{k}.json")
        for a, r in reports.items():
            trials = run_for(a, d, k)["trials"]
            p = r["plateau"]
            for n, vals in [
                (1, r["baseline"]),
                (p["incumbent"], p["incumbent_scores"]),
                (r["selected"], r["final"]),
            ]:
                c = code(t, trials[n - 1]["candidate"]["config"])
                assert scores.setdefault(c, vals) == vals and len(vals) == 3
        records[panel + d + k] = {
            "scores": scores,
            "success": {a: r["plateau"]["confirmed"] for a, r in reports.items()},
        }
    return records


def evaluate(original, fresh):
    prepare()
    packs = panels(original, fresh)
    write(DIR / "packs.json", packs)
    print("Verified six paired panels per task", flush=True)
    frozen = freeze()
    write(WORK / "frozen.json", frozen)
    print("Bound all 63 votes before training", flush=True)
    parallel(fit, KEYS)
    receipt = seal(frozen, packs)
    write(DIR / "locks.json", receipt)
    print(
        "All 189 locks verified, fourth rescue changed",
        len(receipt["changed_validation"]),
        flush=True,
    )
    jobs = [
        (p, f, d, k)
        for p, f in zip(ROUNDS, [original, fresh], strict=True)
        for k, d in product(KEYS, DRAWS)
    ]
    parallel(rescore, jobs)
    write(DIR / "refits.json", measurements())


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Pass the original and fresh private panel directories.")
    evaluate(*[Path(x).resolve() for x in sys.argv[1:]])
