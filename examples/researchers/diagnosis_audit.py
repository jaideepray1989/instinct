"""Compare pre-edit heuristics on the public Diagnosis training examples.

No model is trained or evaluated here. Each adapter exposes the same frozen
feature function found in the participant's starter. The operator key is used
only to grade the predictions after the entire batch is complete.
"""

import csv
from pathlib import Path

import torch

from benchmark.autoresearch import diagnosis, engine


def standardize(x):
    x = x.double()
    return (x - x.mean(0)) / x.std(0).clamp_min(1e-5)


def predict(read, modes, x, y):
    """Rank marginal evidence, then add products with visible context."""
    base = read(x, "standard")
    context = standardize(base)
    labels = y[:, None] if y.is_floating_point() else torch.nn.functional.one_hot(y)
    labels = standardize(labels)
    marginal, joint = {}, {}
    for mode in modes:
        features = read(x, mode)
        changed = standardize(features[:, (features != base).any(0)])
        products = (changed[:, :, None] * context[:, None, :]).flatten(1)
        # Score the strongest standardized correlation for any label or class.
        marginal[mode] = (changed.T @ labels).abs().max().item()
        joint[mode] = max(
            marginal[mode], (standardize(products).T @ labels).abs().max().item()
        )
    return max(marginal, key=marginal.get), max(joint, key=joint.get)


def audit():
    rows = []
    for task in diagnosis.TASKS:
        x, y = engine.public_data(task.id, "train")
        read = diagnosis.build(task, task.baseline).read
        modes = [m for m in task.choices["adapter"] if m != "standard"]
        single, joint = predict(read, modes, x, y)
        order = torch.randperm(len(y), generator=torch.Generator().manual_seed(1337))
        _, shuffled = predict(read, modes, x, y[order])
        rows.append(
            {
                "task": task.id,
                "marginal": single,
                "products": joint,
                "shuffled": shuffled,
            }
        )
    for row in rows:
        task = engine.TASKS[row["task"]]
        row["repair"] = diagnosis.repair(task)["adapter"]
    return rows


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rows = audit()
    for name in ("marginal", "products", "shuffled"):
        hits = sum(row[name] == row["repair"] for row in rows)
        print(f"{name}  {hits}/{len(rows)} pre-edit causes")
    if args.out:
        with args.out.open("x", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
