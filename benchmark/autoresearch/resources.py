"""Descriptive CPU inference diagnostics. Never use these to select a submission.

A fresh, seeded, untrained instance sees a fixed validation batch. Its execution
path may differ from a trained model with data-dependent routing. Timings exclude
I/O, construction, data preparation and instrumentation. Byte counts are logical
tensor payloads, not allocator measurements, peak process RSS or training memory.
"""

import math
import random
import time
from contextlib import ExitStack
from statistics import median

import numpy as np
import torch

from . import engine

WARMUPS = 5
REPEATS = 21


def _payload(output):
    """Count tensors in a single, possibly structured, module return value."""
    if isinstance(output, torch.Tensor):
        return output.numel() * output.element_size()
    if isinstance(output, dict):
        return sum(map(_payload, output.values()))
    if isinstance(output, (tuple, list)):
        return sum(map(_payload, output))
    return 0


def _measure(net, batch):
    counts = engine.size(net)
    model_bytes = sum(_payload(t) for t in (*net.parameters(), *net.buffers()))
    largest = 0

    def observe(_module, _inputs, output):
        nonlocal largest
        largest = max(largest, _payload(output))

    with ExitStack() as hooks:
        for layer in net.modules():
            hooks.callback(layer.register_forward_hook(observe).remove)
        output = net(batch)
        if not torch.isfinite(output).all() or output.device.type != "cpu":
            raise ValueError("Profiling requires a finite CPU model output")
        output_bytes = _payload(output)
        del output

    for _ in range(WARMUPS):
        net(batch)
    samples = []
    for _ in range(REPEATS):
        start = time.perf_counter_ns()
        net(batch)
        samples.append((time.perf_counter_ns() - start) / 1e6)
    if engine.size(net) != counts:
        raise ValueError("Model changed size during profiling")
    mid = median(samples)
    return {
        "device": "cpu",
        "threads": torch.get_num_threads(),
        "weights": "seeded_untrained",
        "batch_size": len(batch),
        "warmups": WARMUPS,
        "repeats": REPEATS,
        "latency_ms": mid,
        "latency_mad_ms": median(abs(t - mid) for t in samples),
        "elements": sum(counts),
        "model_bytes": model_bytes,
        "output_bytes": output_bytes,
        "largest_module_output_bytes": largest,
    }


def profile(task, candidate):
    """Profile one built-in or already reviewed candidate. No fitting or test data."""
    batch = engine.public_data(task.id, "val")[0][: engine.BATCH].clone()
    seed = engine.public_seed(task, "profile")
    with ExitStack() as stack:
        stack.callback(random.setstate, random.getstate())
        stack.callback(np.random.set_state, np.random.get_state())
        stack.enter_context(torch.random.fork_rng(devices=[]))
        random.seed(seed)
        np.random.seed(seed)
        torch.random.default_generator.manual_seed(seed)
        with engine.cpu_limit(), torch.inference_mode():
            return _measure(engine.build(task, candidate).eval(), batch)


def pareto(metric, reference_score, final_score, reference_profile, final_profile):
    """Compare final vs reference. Positive gains favor the final architecture.

    Differences within 5% of the larger median or three times the larger median
    absolute deviation are unresolved for timing. This is a noise heuristic,
    not a statistical test. The relation ignores unresolved dimensions and
    never changes predictive quality gates or experiment scores.
    """
    if metric not in ("accuracy", "ndcg@10", "rmse", "nll"):
        raise ValueError(f"Unknown metric {metric}")
    a, b = reference_profile, final_profile
    if any(a[k] != b[k] for k in ("batch_size", "threads", "device", "weights")):
        raise ValueError("Incompatible profiling conditions")
    for row in (a, b):
        for key in ("model_bytes", "latency_ms", "latency_mad_ms"):
            if not math.isfinite(row[key]) or row[key] < 0:
                raise ValueError(f"Invalid resource measurement for {key}")
    if not all(map(math.isfinite, (reference_score, final_score))):
        raise ValueError("Non-finite quality metric")
    noise = max(
        0.05 * max(a["latency_ms"], b["latency_ms"]),
        3 * max(a["latency_mad_ms"], b["latency_mad_ms"]),
    )
    sign = -1 if metric in ("rmse", "nll") else 1
    gains = {
        "quality": sign * (final_score - reference_score),
        "model_bytes": a["model_bytes"] - b["model_bytes"],
        "latency_ms": a["latency_ms"] - b["latency_ms"],
    }
    tolerance = {"quality": 1e-9, "model_bytes": 0, "latency_ms": noise}
    improved = [k for k, v in gains.items() if v > tolerance[k]]
    regressed = [k for k, v in gains.items() if v < -tolerance[k]]
    if improved and regressed:
        relation = "tradeoff"
    elif improved:
        relation = "dominates"
    elif regressed:
        relation = "dominated"
    else:
        relation = "equivalent"
    return {
        "relation": relation,
        "improved": improved,
        "regressed": regressed,
        "unresolved": [k for k, v in gains.items() if abs(v) <= tolerance[k]],
        "gains": gains,
        "tolerance": tolerance,
    }
