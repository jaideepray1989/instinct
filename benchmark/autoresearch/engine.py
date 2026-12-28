"""Deterministic, paired training and metric accounting for architecture experiments."""

import hashlib
import math
import random
import signal
import time
from contextlib import contextmanager
from functools import lru_cache
from statistics import mean

import numpy as np
import torch
from torch.nn import functional as F

from . import (
    diagnosis,
    discovery,
    interactions,
    language,
    plateau_perception,
    plateau_sequence,
    plateau_structured,
    recsys,
    search,
    structured,
    vision,
)
from .spec import PROTOCOL, SUITES, canonical_name

MODULES = (
    diagnosis,
    discovery,
    interactions,
    language,
    recsys,
    structured,
    vision,
    plateau_perception,
    plateau_sequence,
    plateau_structured,
)
# search.py replaced the first version of Architecture Search. Keep the earlier
# definitions so that saved sessions can still be checked.
RETIRED = {t.id: (t, m) for m in MODULES for t in m.TASKS if t.suite == "search"}
_ACTIVE = [(t, m) for m in MODULES for t in m.TASKS if t.suite != "search"]
_ACTIVE += [(t, search) for t in search.TASKS]
TASKS = {t.id: t for t, _ in _ACTIVE}
OWNERS = {t.id: m for t, m in _ACTIVE}
BUDGET = PROTOCOL.trials
BATCH = PROTOCOL.batch_size
MAX_PARAMETERS = PROTOCOL.max_elements
MAX_SECONDS = PROTOCOL.cpu_seconds_per_fit
VALIDATION = PROTOCOL.validation_seeds
REFITS = PROTOCOL.public_refit_seeds


def task_ids():
    """Use the configured suite order in listings, records and generated pages."""
    order = {name: index for index, name in enumerate(SUITES)}
    return sorted(TASKS, key=lambda key: (order[TASKS[key].suite], key))


def archive_id(task):
    """Stable key used in the original seed derivation, sessions and private packs."""
    number = {"search": 2, "transfer": 3, "plateau": 4}.get(task.suite)
    if number is None:
        return task.id
    return f"v{number}-{task.family}-{task.slug}"


_ARCHIVED = {archive_id(t): t for t in TASKS.values()}
_RETIRED = {archive_id(t): t for t, _ in RETIRED.values()}


def recorded_task(key):
    """Accept previously saved sessions without advertising obsolete identifiers."""
    key = canonical_name(key)
    return TASKS[key] if key in TASKS else _ARCHIVED[key]


def retired_task(key):
    """Return the first version of a Search task, or None for every other task."""
    key = canonical_name(key)
    return RETIRED[key][0] if key in RETIRED else _RETIRED.get(key)


def owner(task):
    """Return the module that defines this version of a task."""
    first, module = RETIRED.get(task.id, (None, None))
    return module if task is first else OWNERS[task.id]


torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


def public_seed(task, split):
    return int.from_bytes(
        hashlib.sha256(f"instinct-1/{archive_id(task)}/{split}".encode()).digest()[:4],
        "big",
    )


def draw(task, split, seed):
    x, y = OWNERS[task.id].data(task, split, seed)
    if (
        len(x) != len(y)
        or len(x) == 0
        or not torch.isfinite(x).all()
        or not torch.isfinite(y).all()
    ):
        raise ValueError("Missing or invalid examples")
    if task.metric == "rmse":
        if not y.is_floating_point():
            raise ValueError("Regression needs floating point targets")
    elif y.dtype != torch.long or y.ndim != 1 or y.min() < 0:
        raise ValueError("Classification needs integer target indices")
    return x.contiguous(), y.contiguous()


@lru_cache(maxsize=9)
def public_data(task_id, split):
    t = TASKS[task_id]
    if split not in ("train", "val") and not (split == "test" and not t.policy.private):
        raise ValueError("Private test data require an evaluator-owned pack")
    return draw(t, split, public_seed(t, split))


def metric(task, logits, y):
    if not torch.isfinite(logits).all():
        raise ValueError("Non-finite predictions")
    if task.metric == "rmse":
        if logits.shape != y.shape:
            raise ValueError(
                f"Expected regression output {tuple(y.shape)}, received {tuple(logits.shape)}"
            )
        return F.mse_loss(logits, y).sqrt().item()
    if logits.ndim != 2 or logits.shape[0] != len(y) or logits.shape[1] <= y.max():
        raise ValueError("Wrong classification output shape")
    if task.metric == "accuracy":
        return (logits.argmax(1) == y).double().mean().item()
    if task.metric == "nll":
        return F.cross_entropy(logits, y).item()
    if task.metric == "ndcg@10":
        order = logits.argsort(dim=1, descending=True, stable=True)[:, :10]
        discount = torch.log2(
            torch.arange(2, order.size(1) + 2, dtype=torch.double)
        ).reciprocal()
        return ((order == y[:, None]) * discount).sum(1).mean().item()
    raise ValueError(task.metric)


@contextmanager
def cpu_limit():
    """Linux single-process CPU budget. This is a guardrail, not a Python sandbox."""

    def expire(*_):
        raise TimeoutError("CPU limit exceeded")

    old = signal.signal(signal.SIGPROF, expire)
    signal.setitimer(signal.ITIMER_PROF, MAX_SECONDS)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_PROF, 0)
        signal.signal(signal.SIGPROF, old)


def build(task, candidate):
    if "source" in candidate:
        # Operator-reviewed Python only. For untrusted proposals use JSON choices.
        namespace = {"__name__": "instinct_candidate"}
        exec(compile(candidate["source"], "<reviewed submission>", "exec"), namespace)
        return namespace["build"](task)
    config = candidate["config"]
    if set(config) != set(task.choices) or any(
        v not in task.choices[k] for k, v in config.items()
    ):
        raise ValueError(
            "Configuration must choose one supported value for every architecture axis"
        )
    return OWNERS[task.id].build(task, dict(config))


def size(net):
    parameters = sum(p.numel() for p in net.parameters())
    buffers = sum(b.numel() for b in net.buffers())
    if not 0 < parameters or parameters + buffers > MAX_PARAMETERS:
        raise ValueError("Model size outside the permitted range")
    if not any(p.requires_grad for p in net.parameters()):
        raise ValueError("Model has no trainable parameters")
    return parameters, buffers


def fit(task, candidate, seed, evaluation):
    train_x, train_y = public_data(task.id, "train")
    x, y = evaluation
    # The first optimizer in a process loads extra PyTorch modules for about three
    # CPU seconds. Create one here so that no model is charged for that import.
    torch.optim.AdamW([torch.zeros(1, requires_grad=True)])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 38091)
    with cpu_limit():
        started = time.process_time()
        net = build(task, candidate)
        if "source" in candidate:
            with torch.random.fork_rng(devices=[]), torch.no_grad():
                probe = train_x[:4].clone()
                expected = OWNERS[task.id].build(task, task.baseline).eval()(probe)
                actual = net.eval()(probe)
                if actual.shape != expected.shape:
                    raise ValueError("Candidate must preserve the starter output shape")
                if task.family == "gr" and not torch.allclose(
                    actual.exp().sum(1), torch.ones(len(probe)), atol=1e-5
                ):
                    raise ValueError(
                        "GR must produce normalized joint log probabilities"
                    )
                if task.family == "sets":
                    for order in (probe.flip(1), probe.roll(1, 1)):
                        if not torch.allclose(net(order), actual, rtol=1e-5, atol=1e-5):
                            raise ValueError(
                                "Set predictions must be permutation invariant"
                            )
                    if (
                        task.suite == "discovery"
                        and net(torch.cat([probe, probe[:, :1]], 1)).shape
                        != expected.shape
                    ):
                        raise ValueError("Support variable numbers of elements per set")
        params, buffers = size(net)
        opt = torch.optim.AdamW(net.parameters(), lr=task.lr, weight_decay=0.01)
        curve = []
        net.train()
        for step in range(task.steps):
            idx = torch.randint(len(train_y), (BATCH,), generator=gen)
            target = train_y[idx]
            pred = net(train_x[idx])
            if task.metric == "rmse":
                if pred.shape != target.shape:
                    raise ValueError("Incorrect regression head")
                loss = F.mse_loss(pred, target)
            else:
                loss = F.cross_entropy(pred, target)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            if step in (0, task.steps // 2, task.steps - 1):
                curve.append(round(loss.item(), 6))
        net.eval()
        with torch.inference_mode():
            predictions = torch.cat([net(batch.clone()) for batch in x.split(256)])
            value = metric(task, predictions, y)
        if not math.isfinite(value) or size(net) != (params, buffers):
            raise ValueError("Invalid score or dynamic parameter count")
        return {
            "seed": seed,
            "score": value,
            "parameters": params,
            "buffers": buffers,
            "loss": curve,
            "cpu_seconds": round(time.process_time() - started, 5),
        }


def evaluate(task, candidate, seeds, evaluation):
    rows = [fit(task, candidate, s, evaluation) for s in seeds]
    if len({(r["parameters"], r["buffers"]) for r in rows}) != 1:
        raise ValueError("Architecture size changed across seeds")
    return {
        "score": mean(r["score"] for r in rows),
        "parameters": rows[0]["parameters"],
        "buffers": rows[0]["buffers"],
        "fits": rows,
    }


def compare(task, base, trial):
    """Signed gains refer to higher-is-better scores. A failed size gate earns no savings."""
    lower = task.metric in ("nll", "rmse")
    delta = (
        (base["score"] - trial["score"]) if lower else (trial["score"] - base["score"])
    )
    savings = 1 - (trial["parameters"] + trial["buffers"]) / (
        base["parameters"] + base["buffers"]
    )
    floor = 0.05 * base["score"] if lower else 0.02
    ok = task.track == "quality" or delta >= -floor - 1e-12
    return {
        "quality_gain": delta,
        "size_saving": savings,
        "eligible": ok,
        "gain": delta if task.track == "quality" else savings if ok else None,
    }
