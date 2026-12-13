"""Exploratory negative control. Keep description availability, randomize product identity."""
import argparse
from pathlib import Path
import json

import numpy as np
import torch
import torch.nn.functional as F

from features import HERE, ROOT, descriptions, read_inputs
from study import FAMILIES, SEEDS, fit, inputs, score, write


def check(encoder, permutations):
    catalog, _ = read_inputs()
    vectors = descriptions(catalog, encoder)
    present = torch.where(vectors.norm(dim=1) > 0)[0]
    train, data = inputs("train"), inputs("val")
    x = data["x"][:, -5:]
    models = []
    for family in FAMILIES:
        for seed in SEEDS:
            net, _ = fit(train, family, seed)
            with torch.inference_mode():
                models.append(torch.cat([net(batch) for batch in data["x"].split(512)]))

    def evaluate(table):
        center = (table[x.clamp_min(0)] * (x >= 0).unsqueeze(-1)).sum(1)
        delta = 3 * (F.normalize(center, dim=1) @ table.T)
        return float(np.mean([score(logits, delta, data)[:, 0].mean() for logits in models]))

    observed = evaluate(vectors)
    lock = json.loads((HERE / "results/selection.json").read_text())
    if abs(observed - lock["scores"]["description"]["ndcg"]) > 1e-8:
        raise ValueError("Could not reproduce the screened validation result")
    rng = torch.Generator().manual_seed(1747)
    null = []
    for _ in range(permutations):
        permuted = vectors.clone()
        permuted[present] = vectors[present[torch.randperm(len(present), generator=rng)]]
        null.append(evaluate(permuted))
    return dict(split="validation", available=len(present), seed=1747, reference=lock["scores"]["mixed"]["ndcg"],
                actual=observed, shuffled_mean=float(np.mean(null)),
                at_least_actual=sum(x >= observed for x in null), shuffled=null)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", type=Path, default=ROOT/"benchmark/.work/encoder")
    parser.add_argument("--out", type=Path, default=HERE/"results/shuffle.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    result = check(args.encoder, 99)
    write(args.out, result)
    print({key: v for key, v in result.items() if key != "shuffled"})
