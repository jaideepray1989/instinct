"""Post hoc. Is the validation difference robust to holding training choices fixed?"""
import csv
import gzip
import io
import json
import logging
import multiprocessing as mp
import os

import numpy as np
from openevolve.config import DatabaseConfig
from openevolve.database import Program, ProgramDatabase

from analyze import CELLS, OUT, write
from evolve import mutate, validation

SEEDS = range(10000, 10512)


def path(m, scores, allowed, start, seed, weights, budget):
    # Same parent policy as the locked search. Mark invalid programs unavailable.
    rng = np.random.default_rng(seed)
    db = ProgramDatabase(DatabaseConfig(num_islands=1, population_size=32, archive_size=3,
                                       random_seed=seed, feature_dimensions=["score", "edits"],
                                       feature_bins=6, log_prompts=False))
    unavailable = set(range(32)) - allowed
    curve = []
    for step in range(1, budget + 1):
        parent = None
        if step == 1:
            recipe = start
        else:
            parent, _ = db.sample(num_inspirations=0)
            recipe = mutate(int(parent.id), unavailable, weights, rng.gumbel(size=32))
        assert recipe not in unavailable
        unavailable.add(recipe)
        code = f"def build(train):\n    return NextItem({m!r}, {recipe}, train)\n"
        p = Program(id=str(recipe), code=code, parent_id=parent.id if parent else None,
                    generation=parent.generation + 1 if parent else 0,
                    metrics=dict(combined_score=float(scores[recipe]), edits=float(recipe.bit_count())))
        if db.add(p, iteration=step, target_island=0) is None:
            raise RuntimeError("Unexpected admission rejection")
        curve.append(scores[int(db.get_best_program().id)])
    return np.mean(curve), curve[-1]


def run(job):
    d, m, fixed, initial = job
    scores = validation()[d, m]
    priors = json.loads((OUT / "priors.json").read_text())
    allowed = {i for i in range(32) if i & fixed == initial}
    budget = len(allowed) // 2
    arm_weights = [np.array(priors[f"{d}/{m}/{a}"]["log_weights"]) for a in ("no_kb", "kb")]
    rows = []
    for seed in SEEDS:
        values = [path(m, scores, allowed, initial, seed, w, budget) for w in arm_weights]
        rows.append([d, m, fixed, initial, budget, seed, *[round(x, 12) for pair in values for x in pair]])
    return rows


def main():
    assert os.environ["PYTHONHASHSEED"] == "0"
    logging.disable(logging.INFO)
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["domain", "model", "fixed_bits", "initial", "budget", "path_seed",
                     "no_kb_aubc", "no_kb_best", "kb_aubc", "kb_best"])
    summary = []
    for fixed in (4, 6):
        jobs = [(d, m, fixed, i) for d, m in CELLS for i in range(8) if (i & fixed) == i]
        with mp.get_context("fork").Pool(6) as pool:
            results = pool.map(run, jobs)
        for rows in results:
            writer.writerows(rows)
        for model in ["all", "gr", "slm", "dnn"]:
            block = np.array([[r[-4:] for r in rows] for rows in results
                              if model in ("all", rows[0][1])]).mean(0)
            for j, metric in enumerate(("aubc", "best")):
                x, y = block[:, j], block[:, j+2]
                summary.append(dict(fixed="lr" if fixed == 4 else "lr+dropout", model=model,
                                    budget=results[0][0][4], metric=metric, no_kb=x.mean(),
                                    kb=y.mean(), delta=(y-x).mean(),
                                    simulation_se=(y-x).std(ddof=1)/np.sqrt(len(x))))
    (OUT / "architecture.csv.gz").write_bytes(gzip.compress(buf.getvalue().encode(), mtime=0))
    write("architecture_summary.csv", summary)


if __name__ == "__main__":
    main()
