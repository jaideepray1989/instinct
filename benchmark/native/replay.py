"""Verify every selected program against its archived validation score and seed."""
import argparse
import csv
import multiprocessing as mp

from analyze import inputs, lines
from engine import init
from engine import evaluate_one
from refit import OUT, select


def replay(row):
    d, f, lab, t = row["domain"], row["model"], row["lab"], row["trial"]
    module = select(lab, t)
    r, _ = evaluate_one(module, d, f, row["seed"], t, split="val", limit=False)
    if r["ndcg"] is None:
        raise RuntimeError(r)
    return dict(lab=lab, domain=d, model=f, trial=t, seed=row["seed"], original=row["ndcg"],
                replay=r["ndcg"], delta=round(r["ndcg"]-row["ndcg"], 10),
                losses_match=int(row["losses"] == r["losses"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--all", action="store_true", help="Replay every successful validation trial")
    args = parser.parse_args()
    init()
    lock, _, _, _ = inputs()
    winners = lock["choices"]
    tasks = [r for r in lines("validation.jsonl.gz") if r["ndcg"] is not None and
             (args.all or winners["{lab}/{domain}/{model}".format(**r)]["20"] == r["trial"])]
    with mp.get_context("fork").Pool(args.workers, maxtasksperchild=40) as pool:
        results = pool.map(replay, tasks, chunksize=1)
    out = OUT/"replay.csv" if not args.all else OUT/"replay_all.csv"
    with out.open("w") as fp:
        w = csv.DictWriter(fp, fieldnames=results[0], lineterminator="\n")
        w.writeheader()
        w.writerows(results)
    print(len(results), "programs replayed. Largest absolute difference",
          max(abs(r["delta"]) for r in results))


if __name__ == "__main__":
    main()
