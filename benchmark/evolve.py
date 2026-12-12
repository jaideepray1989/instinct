"""OpenEvolve with a finite edit grammar. The evaluator exposes one validation score per call."""
import csv
import gzip
import hashlib
import io
import json
import logging
import os
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
from openevolve.config import DatabaseConfig
from openevolve.database import Program, ProgramDatabase

from protocol import ARMS, BUDGETS, DATA, EPOCHS, MODELS, PATH_SEEDS, VALID_SEEDS, bits

OUT = Path("results")
CODES = np.asarray([bits(i) for i in range(32)], dtype=float)


def validation():
    table = defaultdict(dict)
    with (OUT / "validation.csv").open() as f:
        for row in csv.DictReader(f):
            key = row["domain"], row["model"], int(row["recipe"])
            seed = int(row["seed"])
            assert seed not in table[key]
            table[key][seed] = float(row[f"val_{EPOCHS}"])
    assert len(table) == len(DATA) * len(MODELS) * 32
    assert all(sorted(cell) == list(VALID_SEEDS) for cell in table.values())
    return {(d, m): np.array([np.mean(list(table[d, m, i].values())) for i in range(32)])
            for d, m in product(DATA, MODELS)}


def mutate(base, visited, weights, noise):
    choices = [i for i in range(32) if i not in visited]
    nearest = min((i ^ base).bit_count() for i in choices)
    near = [i for i in choices if (i ^ base).bit_count() == nearest]
    logits = (CODES[near] - CODES[base]) @ weights
    return near[int(np.argmax(logits + noise[near]))]


def search(model, arm, seed, weights, evaluate):
    rng = np.random.default_rng(seed)
    db = ProgramDatabase(DatabaseConfig(num_islands=1, population_size=32, archive_size=3,
                                       random_seed=seed, feature_dimensions=["score", "edits"],
                                       feature_bins=6, log_prompts=False))
    visited = {}
    for step in range(1, max(BUDGETS) + 1):
        parent = None
        if step == 1:
            recipe = 0
        elif arm == "random":
            recipe = int(rng.choice([i for i in range(32) if i not in visited]))
        else:
            parent, _ = db.sample(num_inspirations=0)
            recipe = mutate(int(parent.id), visited, weights, rng.gumbel(size=32))
        assert recipe not in visited
        fitness = float(evaluate(recipe))
        visited[recipe] = fitness
        code = f"def build(train):\n    return NextItem({model!r}, {recipe}, train)\n"
        p = Program(id=str(recipe), code=code, parent_id=parent.id if parent else None,
                    generation=parent.generation + 1 if parent else 0,
                    metrics=dict(combined_score=fitness, edits=float(recipe.bit_count())))
        if db.add(p, iteration=step, target_island=0) is None:
            raise RuntimeError("Unexpected admission rejection")
        best = int(db.get_best_program().id)
        assert visited[best] == max(visited.values())
        yield (step, parent.id if parent else "", recipe, best, f"{fitness:.12f}", f"{visited[best]:.12f}")


def replay():
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise RuntimeError("Run with PYTHONHASHSEED=0 for deterministic archive iteration.")
    logging.disable(logging.INFO)
    table = validation()
    priors = json.loads((OUT / "priors.json").read_text())
    trace = io.StringIO()
    writer = csv.writer(trace, lineterminator="\n")
    writer.writerow(["domain", "model", "arm", "path_seed", "trial", "parent", "recipe",
                     "winner", "validation", "best"])
    finalists = {}
    for d, m in product(DATA, MODELS):
        scores = table[d, m]
        selected = {0}
        for arm, seed in product(ARMS, PATH_SEEDS):
            weights = (np.array(priors[f"{d}/{m}/{arm}"]["log_weights"])
                       if arm in ARMS[:3] else np.zeros(5))
            for row in search(m, arm, seed, weights, scores.__getitem__):
                writer.writerow([d, m, arm, seed, *row])
                if row[0] in BUDGETS:
                    selected.add(row[3])
        # Only analysis and reference refits have access to this maximum.
        selected.add(int(scores.argmax()))
        finalists[f"{d}/{m}"] = sorted(selected)
    return gzip.compress(trace.getvalue().encode(), mtime=0), finalists


def lock():
    trace, finalists = replay()
    (OUT / "paths.csv.gz").write_bytes(trace)
    inputs = ["protocol.py", "models.py", "train.py", "prepare.py", "priors.py", "evolve.py",
              "PROTOCOL.md", "inputs.sha256", "results/datasets.json", "results/retrieval.json",
              "results/priors.json", "results/validation.csv", "results/paths.csv.gz"]
    hashes = {k: hashlib.sha256(Path(k).read_bytes()).hexdigest() for k in inputs}
    (OUT / "lock.json").write_text(json.dumps(dict(hashes=hashes, finalists=finalists), indent=2) + "\n")
    print("Unique finalists", sum(map(len, finalists.values())))


if __name__ == "__main__":
    lock()
