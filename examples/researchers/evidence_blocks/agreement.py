"""Optional public-training diagnostic for a frozen sixth-edit ranking.

Only call on trusted programs reviewed for CPU execution. Targets are used by
the host for scoring and loss derivatives. No optimizer, parameter update,
fit, validation lookup or memory write occurs here.
"""

import random
from copy import deepcopy
from hashlib import sha256
from itertools import combinations
from math import isfinite, log2
from statistics import mean

from ..variants import _valid_vote
from .diversity import _isolated

SEEDS = (712, 913, 1579)
BATCHES = 4
ROWS = 64
EPS = 1e-12


def ndcg(scores, targets):
    """Mean single-relevant-item NDCG@10, averaging the ranks tied at the target."""
    import torch

    if (
        scores.ndim != 2
        or not scores.numel()
        or not scores.is_floating_point()
        or targets.dtype != torch.long
        or targets.shape != (len(scores),)
        or not torch.isfinite(scores).all()
        or targets.min() < 0
        or targets.max() >= scores.shape[1]
    ):
        raise ValueError("Invalid ranking scores or targets")
    relevant = scores.gather(1, targets[:, None])
    ahead = (scores > relevant).sum(1)
    tied = (scores == relevant).sum(1)
    # Prefix sums include zeros past rank ten, so the whole tie contributes.
    discounts = torch.tensor(
        [0.0]
        + [1 / log2(r + 1) if r <= 10 else 0.0 for r in range(1, scores.shape[1] + 1)],
        dtype=torch.float64,
        device=scores.device,
    ).cumsum(0)
    return float(((discounts[ahead + tied] - discounts[ahead]) / tied).mean())


def alignment(matrix):
    """Cosine of loss gradients for all pairs of different training batches."""
    import torch

    if (
        matrix.ndim != 2
        or matrix.shape[0] < 2
        or not matrix.shape[1]
        or not matrix.is_floating_point()
        or not torch.isfinite(matrix).all()
    ):
        raise ValueError("Expected at least two finite gradient vectors")
    x = matrix.detach().double()
    scale = x.norm(dim=1, keepdim=True)
    unit = x / torch.where(scale > 0, scale, torch.ones_like(scale))
    return mean(float((a @ b).clamp(-1, 1)) for a, b in combinations(unit, 2))


def _profile(task, source, seed, x, y):
    import numpy as np
    import torch

    from benchmark.autoresearch import engine

    random.seed(seed)
    np.random.seed(seed)
    torch.random.default_generator.manual_seed(seed)
    net = engine.build(task, {"source": source}).eval()
    params = [p for p in net.parameters() if p.requires_grad]
    if not params:
        raise ValueError("Expected trainable parameters")
    gradients = []
    quality = []
    # Compute each derivative at exactly the same initial parameters.
    for a, b in zip(x.split(ROWS), y.split(ROWS), strict=True):
        scores = net(a.clone())
        width = 16 if task.family == "dnn" else 64
        if scores.shape != (len(b), width):
            raise ValueError("Incorrect shape")
        quality.append(ndcg(scores.detach(), b))
        loss = torch.nn.functional.cross_entropy(scores, b)
        grad = torch.autograd.grad(loss, params, allow_unused=True)
        gradients.append(
            torch.cat(
                [
                    (g if g is not None else torch.zeros_like(p)).detach().reshape(-1)
                    for g, p in zip(grad, params, strict=True)
                ]
            )
        )
    return {"ndcg": mean(quality), "alignment": alignment(torch.stack(gradients))}


def profile(task, sources):
    """Run the same three initializations on four fixed public training batches."""
    from benchmark.autoresearch import engine

    if (
        task.family not in ("dnn", "gr")
        or task.suite != "discovery"
        or task.metric != "ndcg@10"
        or not sources
    ):
        raise ValueError("Expected a DNN or GR discovery menu")
    with _isolated():
        x, y = engine.public_data(task.id, "train")
        n = BATCHES * ROWS
        if len(x) < n or len(y) != len(x):
            raise ValueError("Insufficient public training rows")
        return {
            k: [_profile(task, sources[k], seed, x[:n], y[:n]) for seed in SEEDS]
            for k in sorted(sources)
        }


def _valid(values):
    def valid(x, lo):
        return type(x) in (int, float) and lo <= x <= 1 and isfinite(x)

    return (
        isinstance(values, list)
        and len(values) == len(SEEDS)
        and all(
            isinstance(row, dict)
            and set(row) == {"ndcg", "alignment"}
            and valid(row["ndcg"], 0)
            and valid(row["alignment"], -1)
            for row in values
        )
    )


def choose(vote, measurements):
    """Prefer the highest-reviewed alternative that wins both checks on two seeds."""
    if (
        not isinstance(vote, dict)
        or not isinstance(vote.get("reasons"), dict)
        or not vote["reasons"]
        or not _valid_vote(vote, vote["reasons"])
    ):
        raise ValueError("Expected a complete vote")
    result = deepcopy(vote)
    order = result["order"]
    first = order[0]
    log = {"action": "keep", "original": first, "selected": first}
    if (
        not isinstance(measurements, dict)
        or set(order) != set(measurements)
        or not all(_valid(v) for v in measurements.values())
    ):
        return result, dict(log, reason="Incomplete training diagnostic")
    support = {
        key: sum(
            z["alignment"] > 0 and all(z[m] > b[m] + EPS for m in ("ndcg", "alignment"))
            for z, b in zip(measurements[key], measurements[first], strict=True)
        )
        for key in order[1:]
    }
    log["support"] = support
    for key in order[1:]:
        if support[key] >= 2:
            order.remove(key)
            order.insert(0, key)
            # The original reviewer's confidence concerned a different proposal.
            result["clear"] = False
            return result, dict(log, action="promote", selected=key)
    return result, log


def reviewer(task, decide, *, approved_programs, report):
    """Wrap a contrast.run decision callback, with an explicit source allowlist.

    The approval set contains SHA-256 digests of complete programs, not just
    branch bodies. Never create this allowlist from untrusted callback output.
    A report is local to a single session. Callers should retain the original
    vote alongside the new ranking.
    """
    trusted = frozenset(approved_programs)

    def review(packet):
        if packet.get("stage") != "review":
            return decide(packet)
        vote = decide(deepcopy(packet))
        sources = packet["candidates"]
        if not _valid_vote(vote, sources):
            return vote
        if (
            packet["state"]["problem"] != task.problem
            or packet["state"]["family"] != task.family
            or packet["state"].get("task_id", task.id) != task.id
            or packet["state"]["through"] != 6
        ):
            raise ValueError("Mismatched review context")
        trace = {"vote": deepcopy(vote)}
        keys = {k: sha256(src.encode()).hexdigest() for k, src in sources.items()}
        if not set(keys.values()) <= trusted:
            report(
                dict(trace, action="keep", reason="Missing approval for full program")
            )
            return vote
        try:
            measurements = profile(task, sources)
        except (
            RuntimeError,
            TimeoutError,
            TypeError,
            ValueError,
            IndexError,
            AttributeError,
        ) as exc:
            report(
                dict(
                    trace,
                    action="keep",
                    reason="Training diagnostic failed",
                    error=type(exc).__name__,
                )
            )
            return vote
        updated, decision = choose(vote, measurements)
        report(dict(trace, programs=keys, measurements=measurements, **decision))
        return updated

    return review
