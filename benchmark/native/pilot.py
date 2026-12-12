"""Generate matched outcome cards from two additional data sources."""
import csv
import json
import multiprocessing as mp
import sys
from itertools import product
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train
from models import NextItem

CORPORA = ("ml1m", "patio")
SEEDS = (4217, 6761, 8243)
EDITS = {
    "base": "Use unmodified starter, five items, AdamW 0.003.",
    "lr": "Raise starter AdamW learning rate to 0.01.",
    "long": "At 0.01, use 20 history items instead of 5.",
    "pop": "At 0.01, add 0.6 log(1 + train item count) to the inference logits.",
    "content": "At 0.01, add 8 times cosine of mean last-5 title vector and candidate title at inference.",
    "pairs": "At 0.01, add 2 log(1 + sum of directed prefix-to-target counts for last 5 items) at inference.",
    "balanced": "As pairs, divide each count by sqrt((1 + prefix item count)(1 + target count)), multiply by 100 before log1p.",
    "recent": "As balanced, collect counts from last 3 prefix items only. Score with last 3 items.",
    "mixed": "As balanced, add 5 times title cosine and 0.3 log(1 + train item count) at inference."
}


class Probe(nn.Module):
    def __init__(self, family, edit, pack):
        super().__init__()
        self.base = NextItem(family, int(edit == "long"), pack)
        self.edit = edit
        self.pack = pack
        self.width = 3 if edit == "recent" else 5
        if edit in ("balanced", "mixed", "recent", "pairs"):
            n = len(pack["pop"])
            edges = torch.zeros(n, n)
            for col in pack["x"][:, -self.width:].T:
                ok = col >= 0
                edges.index_put_((col[ok], pack["y"][ok]), torch.ones(int(ok.sum())), accumulate=True)
            if edit != "pairs":
                scale = (1+pack["pop"].float()).rsqrt()
                edges.mul_(scale[:, None]).mul_(scale[None, :]).mul_(100)
            self.edges = edges

    def forward(self, x):
        score = self.base(x)
        if self.training:
            return score
        prefix = x[:, -self.width:]
        if hasattr(self, "edges"):
            votes = sum(self.edges[col.clamp_min(0)] * (col >= 0)[:, None] for col in prefix.T)
            score += 2 * votes.log1p()
        if self.edit in ("pop", "mixed"):
            score += (.6 if self.edit == "pop" else .3) * self.pack["pop"].float().log1p()
        if self.edit in ("content", "mixed"):
            text = self.pack["text"]
            h = (text[prefix.clamp_min(0)] * (prefix >= 0).unsqueeze(-1)).sum(1)
            score += (8 if self.edit == "content" else 5) * (F.normalize(h) @ text.T)
        return score


def job(item):
    d, family, seed = item
    pack = train.data(d, "train")
    rows = []
    for edit in EDITS:
        torch.manual_seed(seed)
        net = Probe(family, edit, pack)
        opt = torch.optim.AdamW(net.parameters(), lr=.003 if edit == "base" else .01)
        gen = torch.Generator().manual_seed(seed + 91253)
        for epoch in range(5):
            idx = torch.randperm(len(pack["x"]), generator=gen)[:4096]
            for ids in idx.split(256):
                opt.zero_grad(set_to_none=True)
                F.cross_entropy(net(pack["x"][ids]), pack["y"][ids]).backward()
                opt.step()
        score = train.evaluate(net, train.data(d, "val"), pack["pop"])[0][0]
        rows.append([d, family, seed, edit, round(float(score), 10)])
    return rows


if __name__ == "__main__":
    torch.set_num_threads(1)
    with mp.get_context("fork").Pool(5) as pool:
        blocks = pool.map(job, product(CORPORA, ("gr", "slm", "dnn"), SEEDS))
    with Path("results/pilot.csv").open("w") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["domain", "model", "seed", "edit", "ndcg"])
        writer.writerows(row for block in blocks for row in block)
    Path("results/interventions.json").write_text(json.dumps(EDITS, indent=2)+"\n")
