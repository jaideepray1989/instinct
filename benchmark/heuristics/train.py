"""Batched CPU trainer. Every arm and refit has separate trainable parameters."""

import json
import random
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256

import torch
from torch.nn import functional as F

from .catalog import HISTORY_FITS, REFITS, STREAMS, digest, spec, target_id
from .encoders import ENCODERS


def seed(*parts):
    return int.from_bytes(sha256(json.dumps(parts).encode()).digest()[:8], "big") >> 1


def population(stream, domain):
    """A cohort has a fixed mix of six response drivers and a nuisance scale."""
    rng = random.Random(seed("population", stream, domain))
    w = [rng.uniform(0.15, 1.0) ** 2.7 for _ in range(6)]
    w[rng.randrange(6)] *= 1.6
    return torch.tensor(w), rng.uniform(0.68, 1.44)


def _sample(stream, domain, gen, n, replicas):
    w, spread = population(stream, domain)
    z = torch.randn((n * replicas, 13, 16), generator=gen)
    if STREAMS[stream].metric == "rmse":
        z[:, 1::2] *= spread
    components, pairs = ENCODERS[stream](z)
    y = torch.stack(components, dim=-1)
    if STREAMS[stream].metric == "rmse":
        # These population statistics are fixed, independent of the evaluation split.
        fixed = torch.Generator().manual_seed(seed("units", stream, domain))
        ref = torch.randn((1024, 13, 16), generator=fixed)
        ref[:, 1::2] *= spread
        ref = torch.stack(ENCODERS[stream](ref)[0], dim=1)
        u = (y - ref.mean(0)) / ref.std(0).clamp_min(0.01)
        response = u @ (w / w.norm()) + 0.25 * u[:, 0].tanh() * u[:, 2].tanh()
        response += torch.randn(response.shape, generator=gen) * 0.28
    else:
        driver = torch.multinomial(w, len(z), replacement=True, generator=gen)
        response = y.gather(1, driver[:, None]).flatten()
        jitter = torch.rand(len(z), generator=gen) < 0.09 * spread
        response[jitter] = torch.randint(16, (int(jitter.sum()),), generator=gen)
    return pairs, response.reshape(replicas, n)


def examples(stream, domain, gen, n, replicas):
    pairs, response = _sample(stream, domain, gen, n, replicas)
    # Zero pad each switch separately. Paired initialization never depends on a mask.
    paths = []
    for off, on in pairs:
        size = max(off.size(1), on.size(1))
        paths.append(torch.stack([F.pad(x, (0, size - x.size(1))) for x in (off, on)]))
    features = torch.cat(
        [
            x[[(a >> bit) & 1 for a in range(8)]]
            for bit, x in zip((2, 1, 0), paths, strict=True)
        ],
        dim=-1,
    )
    return features.reshape(8, replicas, n, -1), response


def train(stream, domain, draw, replicas=6, *, examples_per_fit=384, evaluation=512):
    """Regenerate training and evaluation samples, fit eight networks per seed and score."""
    gen = torch.Generator().manual_seed(seed(stream, domain, draw))
    n = examples_per_fit
    x, y = examples(stream, domain, gen, n + evaluation, replicas)
    mean = x[:, :, :n].mean(2, keepdim=True)
    std = x[:, :, :n].std(2, keepdim=True).clamp_min(0.12)
    x = ((x - mean) / std).clamp(-6, 6)
    width = x.size(-1)
    outputs = 1 if STREAMS[stream].metric == "rmse" else 16

    def layer(d, k):
        init = torch.randn(replicas, d, k, generator=gen) * (0.7 / d**0.5)
        return torch.nn.Parameter(init.repeat(8, 1, 1)), torch.nn.Parameter(
            torch.zeros(replicas * 8, 1, k)
        )

    a, b, c, d = (*layer(width, 32), *layer(32, outputs))

    def model(features):
        features = features.reshape(replicas * 8, -1, width)
        return torch.bmm(F.silu(torch.bmm(features, a) + b), c) + d

    opt = torch.optim.AdamW([a, b, c, d], lr=0.027, weight_decay=0.02)
    row = torch.arange(replicas)[:, None]
    for _ in range(36):
        index = torch.randint(n, (replicas, 48), generator=gen)
        logits = model(x[:, row, index])
        labels = y[row, index].repeat(8, 1)
        if outputs == 1:
            loss = F.mse_loss(logits[:, :, 0], labels, reduction="sum") / 48
        else:
            loss = (
                F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="sum")
                / 48
            )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        scores = model(x[:, :, n:]).reshape(8, replicas, evaluation, outputs)
        truth = y[:, n:].expand(8, -1, -1)
        if outputs == 1:
            values = (scores[:, :, :, 0] - truth).square().mean(2).sqrt()
        elif STREAMS[stream].metric == "nll":
            values = -scores.log_softmax(-1).gather(-1, truth[..., None]).mean((2, 3))
        else:
            ranking = scores.argsort(dim=3, descending=True, stable=True)[:, :, :, :10]
            dcg = (ranking == truth[..., None]) / torch.arange(2, 12).float().log2()
            values = dcg.sum(3).mean(2)
    if not torch.isfinite(values).all():
        raise ValueError("Nonfinite fit")
    return [[round(v, 7) for v in scores] for scores in values.tolist()]


def cues(stream, domain):
    """One fixed, public 96-example training audit. No optimization or validation labels."""
    gen = torch.Generator().manual_seed(seed("audit", stream, domain))
    paths, y = _sample(stream, domain, gen, 96, 1)
    y = y[0]
    if y.dtype == torch.long:
        y = F.one_hot(y, 16).float()
    else:
        y = y[:, None]

    def standard(z):
        return (z - z.mean(0)) / z.std(0).clamp_min(0.05)

    return [
        [round(float((standard(v).T @ standard(y)).abs().max() / 95), 4) for v in pair]
        for pair in paths
    ]


def _build(entry, *, key):
    stream, domain, role = entry
    out = {"cue": cues(stream, domain)}
    if role == "source":
        out["observations"] = train(stream, domain, "prior", HISTORY_FITS)
    else:
        # The two exploratory draws share a seed between arms, the
        # final-selection panel and the two private workloads do not.
        out["explore"] = train(stream, domain, "probe", 2, evaluation=64)
        out["selection"] = train(stream, domain, "shortlist", 1, evaluation=48)
        out["packs"] = [
            train(stream, domain, [key, index], REFITS, evaluation=768)
            for index in (1, 2)
        ]
    return out


def build(key, workers=1):
    torch.set_num_threads(1)
    cfg = spec()
    jobs = [
        (s, i, r)
        for s, c in cfg.items()
        for r in ("source", "target")
        for i in c[r + "s"]
    ]
    fit = partial(_build, key=key)
    result = {
        "protocol": digest(cfg),
        "draw": digest(key),
        "sources": {},
        "targets": {},
    }
    with ProcessPoolExecutor(workers) as pool:
        for job, record in zip(jobs, pool.map(fit, jobs), strict=True):
            s, i, role = job
            if role == "target":
                result["targets"][target_id(s, i)] = record
            else:
                result["sources"].setdefault(s, []).append(record)
    return result
