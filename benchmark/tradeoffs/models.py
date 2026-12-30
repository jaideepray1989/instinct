"""Small two-head ranking architectures. Every candidate sees the same examples."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

WIDTH = 32
STEPS = 128


class Ranker(nn.Module):
    def __init__(self, fields, architecture):
        super().__init__()
        self.name = architecture
        w = WIDTH
        self.bottom = nn.Sequential(nn.Linear(fields, w), nn.SiLU())
        self.heads = nn.ModuleList(
            nn.Sequential(nn.Linear(w, 16), nn.SiLU(), nn.Linear(16, 1))
            for _ in range(2)
        )
        if architecture in ("stitch", "transfer", "detached", "conditional"):
            self.other = nn.Sequential(nn.Linear(fields, w), nn.SiLU())
        if architecture == "stitch":
            self.mix = nn.Parameter(torch.eye(2))
        elif architecture in ("transfer", "detached", "gate", "residual"):
            self.project = nn.Linear(w, w)
            if architecture == "residual":
                nn.init.zeros_(self.project.weight)
                nn.init.zeros_(self.project.bias)
        elif architecture == "rivals":
            self.context = nn.Sequential(nn.Linear(2 * w, w), nn.SiLU())
        elif architecture in ("experts", "static"):
            self.experts = nn.Sequential(nn.Linear(w, 3 * w), nn.SiLU())
            if architecture == "experts":
                self.route = nn.Linear(w, 6)
            else:
                self.static = nn.Parameter(torch.zeros(2, 3))
        elif architecture == "masks":
            self.mask = nn.Linear(w, 2 * w)
        elif architecture not in ("shared", "normalize", "conditional"):
            raise ValueError("Unregistered architecture")

    def forward(self, x):
        name = self.name
        h = self.bottom(x)
        a = b = h
        if name == "rivals":
            other = (h.sum(1, keepdim=True) - h) / (h.shape[1] - 1)
            a = b = self.context(torch.cat([h, other], dim=-1))
        elif name == "normalize":
            a = b = (h - h.mean(1, keepdim=True)) / h.std(
                1, keepdim=True, correction=0
            ).clamp_min(0.05)
        elif name == "gate":
            a = b = h * self.project(h).sigmoid()
        elif name == "residual":
            a = b = h * (1 + self.project(h))
        elif name == "masks":
            a, b = (
                h.unsqueeze(-2) * self.mask(h).unflatten(-1, (2, WIDTH)).sigmoid()
            ).unbind(-2)
        elif name in ("experts", "static"):
            bank = self.experts(h).unflatten(-1, (3, WIDTH))
            logits = (
                self.route(h).unflatten(-1, (2, 3))
                if name == "experts"
                else self.static
            )
            a, b = (logits.softmax(-1) @ bank).unbind(-2)
        elif name == "stitch":
            a, b = (self.mix @ torch.stack([h, self.other(x)], dim=-2)).unbind(-2)
        elif name in ("transfer", "detached"):
            b = self.other(x) + self.project(h.detach() if name == "detached" else h)
        elif name == "conditional":
            b = self.other(x)
        left, right = self.heads[0](a), self.heads[1](b)
        if name == "conditional":
            joint = left.sigmoid() * right.sigmoid()
            right = torch.logit(joint.clamp(1e-6, 1 - 1e-6))
        return torch.cat([left, right], dim=-1)


def load_packet(root, domain, split, stats=None):
    with np.load(root / f"{domain}-{split}.npz", allow_pickle=False) as data:
        x = torch.from_numpy(data["x"])
        if stats is None:
            if split != "train":
                raise ValueError("Only training features can set normalization")
            stats = x.mean((0, 1)), x.std((0, 1)).clamp_min(0.01)
        x = ((x - stats[0]) / stats[1]).clamp(-6, 6)
        return x, data["gains"], data["cluster"], stats


def fit(architecture, train_x, gains, eval_x, seed):
    torch.manual_seed(seed)
    model = Ranker(train_x.shape[-1], architecture)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    rewards = torch.from_numpy(np.ascontiguousarray(gains))
    target = rewards / rewards.sum(1, keepdim=True).clamp_min(1e-8)
    # Separate RNG keeps example order identical even when parameter counts differ.
    schedule = torch.randint(
        len(train_x),
        (STEPS, 64 if train_x.shape[1] == 32 else 192),
        generator=torch.Generator().manual_seed(seed + 3301),
    )
    for idx in schedule:
        outputs = model(train_x[idx])
        y = target[idx]
        active = y.sum(1).sum(0).clamp_min(1)
        listwise = -(outputs.log_softmax(1) * y).sum((0, 1)) / active
        loss = listwise.mean() + 0.2 * F.binary_cross_entropy_with_logits(
            outputs, rewards[idx]
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
    model.eval()
    with torch.no_grad():
        predictions = torch.cat([model(batch) for batch in eval_x.split(512)])
    if not predictions.isfinite().all():
        raise ValueError(f"Non-finite scores from {architecture}")
    return predictions.numpy()
