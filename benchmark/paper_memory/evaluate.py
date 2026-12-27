"""Freeze both Astra arms together, validate receipts and refit on two private packs."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from statistics import mean

from benchmark.autoresearch import engine, judge, plateau, scoring, study

from .experiment import code, feedback, order, packet, sessions
from .retrieval import CARDS, PLAN, ROOT, attribution, check_graphs

PACKS = ("pack1", "pack2")


def require(ok, label):
    if not ok:
        raise ValueError(f"Inconsistent evidence: {label}")


def write_rows(file, records):
    with file.open("x", encoding="utf-8") as stream:
        for row in records:
            stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
            stream.flush()


def load_rows(file):
    return [json.loads(s) for s in file.read_text().splitlines()]


def collect(root):
    """The participant never receives validation logs for another session."""
    for seed, arm, name in sessions():
        folder = root / "operator" / name
        lab = root / "participants" / name
        batch, final = [
            json.loads((folder / f"{kind}.json").read_text())
            for kind in ("batch", "last")
        ]
        require(
            (lab / "feedback.txt").read_text() == feedback([x["run"] for x in batch]),
            name,
        )
        for key, one, two in zip(order(seed), batch, final, strict=True):
            run = two["run"]
            require(
                run["task"] == key == one["run"]["task"]
                and one["run"]["trials"] == run["trials"][:7],
                key,
            )
            yield {
                "arm": arm,
                "order_seed": seed,
                "batch": one["proposal"],
                "last": two["proposal"],
                "decisions": [one["decision"], two["decision"]],
                "run": run,
            }


def verify_lock(item, key, arm, seed, *, attribution_for_history=None):
    run = item["run"]
    task = study.check_lock(run)
    require(task.id == key and item["arm"] == arm and item["order_seed"] == seed, key)
    prefix = plateau.check_prefix(run)
    inc = prefix["trials"][prefix["lock"]["selected"] - 1]["validation"]
    rows = run["trials"]
    require(
        len(rows) == 8
        and run["scoring"] == scoring.RULE_ID
        and not run["lock"]["invalid"],
        key,
    )
    require(run["lock"]["selected"] == run["lock"]["validation_best"], key)
    taken = set()
    for i, row in enumerate(rows, 1):
        cfg = row["candidate"]["config"]
        require(row["trial"] == i and cfg in task.grid(), key)
        value = code(task, cfg)
        require(value not in taken, key)
        taken.add(value)
        if i <= 4:
            continue
        v = row["validation"]
        require([f["seed"] for f in v["fits"]] == list(engine.VALIDATION), key)
        require(v["score"] == mean(f["score"] for f in v["fits"]), key)
        require(
            all(v[k] == f[k] for f in v["fits"] for k in ("buffers", "parameters")), key
        )
        expected = engine.compare(task, rows[0]["validation"], v)
        if task.track == "perf":
            expected["incumbent_eligible"] = scoring.gate(task, inc, v)
            if not expected["incumbent_eligible"]:
                expected.update(eligible=False, gain=None)
        require(all(row[k] == x for k, x in expected.items()), key)
    for label, part, decision in zip(
        ("batch", "last"), (rows[4:7], rows[7:]), item["decisions"], strict=True
    ):
        proposal = item[label]
        require(
            proposal["codes"]
            == [code(task, row["candidate"]["config"]) for row in part],
            key,
        )
        require(
            all(
                row["hypothesis"] == proposal["why"] + " | " + proposal["check"]
                for row in part
            ),
            key,
        )
        if attribution_for_history is not None:
            history = rows[:4] if label == "batch" else rows[:7]
            require(decision == attribution_for_history(task, proposal, history), key)
        elif arm == "reflect":
            require(decision == attribution(task, proposal), key)
        else:
            require(proposal["tag"] == "-" and decision is None, key)


def receipts(rows, packs):
    check_graphs()
    require(
        len(set(packs.values())) == len(PACKS) and set(packs) == set(PACKS),
        "pack reuse",
    )
    cursor = iter(rows)
    packets = {}
    for seed, arm, name in sessions():
        packets[name] = study.digest(packet(seed, arm))
        for key in order(seed):
            item = next(cursor, None)
            require(item is not None, name)
            verify_lock(item, key, arm, seed)
    require(next(cursor, None) is None, "extra session")
    return {
        "plan": study.digest(PLAN),
        "papers": judge.sha(CARDS),
        "prompt": judge.sha(ROOT / "worker.txt"),
        "scoring": scoring.RULE_ID,
        "packets": packets,
        "packs": packs,
        "locks": study.digest([r["run"]["commitment"] for r in rows]),
        "submissions": study.digest(rows),
    }


def verify_refit(run, result, pack):
    task = engine.TASKS[run["task"]]
    key = task.id
    selected = run["lock"]["selected"]
    require(
        (
            result["task"],
            result["track"],
            result["metric"],
            result["pack"],
            result["commitment"],
            result["selected"],
        )
        == (key, task.track, task.metric, pack, run["commitment"], selected),
        key,
    )
    p = result["plateau"]
    inc = plateau.record(task)["lock"]["selected"]
    require(p["incumbent"] == inc and result["examples"] > 0, key)
    for index, values, elements in (
        (1, result["baseline"], result["baseline_size"]),
        (inc, p["incumbent_scores"], p["incumbent_size"]),
        (selected, result["final"], result["final_size"]),
    ):
        val = run["trials"][index - 1]["validation"]
        require(
            len(values) == len(engine.REFITS)
            and elements == val["parameters"] + val["buffers"],
            key,
        )
    expect = scoring.assess(
        task, run, result, inc, p["incumbent_scores"], p["incumbent_size"]
    )
    require(
        expect == result["assessment"] and result["eligible"] == expect["eligible"], key
    )
    for target, source in [
        ("test_delta", "delta"),
        ("validation_delta", "validation_delta"),
        ("confirmed", "confirmed"),
        ("supported", "supported"),
    ]:
        require(p[target] == expect[source], key)
    if selected == inc:
        require(result["final"] == p["incumbent_scores"], key)
    sign = -1 if task.metric in ("rmse", "nll") else 1
    for base, record in [
        (p["incumbent_scores"], p["paired_quality_deltas"]),
        (result["baseline"], result["paired_quality_gains"]),
    ]:
        require(
            [sign * (a - b) for a, b in zip(result["final"], base, strict=True)]
            == record,
            key,
        )
    compare = engine.compare(
        task,
        *(
            scoring.measurement(result[k], result[k + "_size"])
            for k in ("baseline", "final")
        ),
    )
    if not expect["eligible"]:
        compare.update(eligible=False, gain=None)
    require(all(result[k] == v for k, v in compare.items()), key)


def verified(folder):
    log = load_rows(folder / "sessions.jsonl")
    rc = json.loads((folder / "receipts.json").read_text())
    require(receipts(log, rc["packs"]) == rc, "receipts")
    by_pack = [load_rows(folder / f"{p}.jsonl") for p in PACKS]
    # Identical architectures on the same task must see identical data and seeds.
    matched = {}
    for item, *results in zip(log, *by_pack, strict=True):
        run = item["run"]
        for pack, result in zip(PACKS, results, strict=True):
            verify_refit(run, result, rc["packs"][pack])
            p = result["plateau"]
            for index, scores in [
                (1, result["baseline"]),
                (p["incumbent"], p["incumbent_scores"]),
                (result["selected"], result["final"]),
            ]:
                k = (
                    pack,
                    run["task"],
                    study.digest(run["trials"][index - 1]["candidate"]),
                )
                require(matched.setdefault(k, scores) == scores, k)
        yield item, *results


def refit(args):
    run, path = args
    return judge.score(run, path)


def check_replication(root):
    """Operator-only check of the actual private tensors and paired seed lists."""
    import torch

    for key in order(PLAN["order_seeds"][0]):
        task = engine.TASKS[key]
        a, b = [judge.private_data(task, root / name) for name in PACKS]
        require(set(a[1]).isdisjoint(b[1]), f"overlapping seeds for {key}")
        require(not torch.equal(a[0][0], b[0][0]), f"repeated inputs for {key}")


def evaluate(root, out, workers):
    packs = {
        p: study.digest(json.loads((root / p / "manifest.json").read_text()))
        for p in PACKS
    }
    rows = list(collect(root))
    rc = receipts(rows, packs)
    out.mkdir(parents=True, exist_ok=False)
    write_rows(out / "sessions.jsonl", rows)
    (out / "receipts.json").write_text(json.dumps(rc, indent=2) + "\n")
    print("Locked", len(rows), rc["locks"], flush=True)
    check_replication(root)
    with ProcessPoolExecutor(workers, mp_context=get_context("fork")) as pool:
        for p in PACKS:
            write_rows(
                out / f"{p}.jsonl",
                pool.map(refit, ((item["run"], root / p) for item in rows)),
            )
            print("Scored", p, flush=True)
    print("Verified", len(list(verified(out))), "sessions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    evaluate(args.root, args.out, args.workers)
