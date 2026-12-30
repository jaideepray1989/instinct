"""Profile approved output layers before the two matched authors choose a block."""

from copy import deepcopy
from hashlib import sha256
from math import isfinite, sqrt

from .. import reserve
from . import agreement, matched
from .diversity import _isolated

SEEDS = (712, 913, 1579)
BATCHES = 4
ROWS = 64
DIRECTIONS = 12
WEIGHT = "correction.readout.weight"

GUIDE = """Both attachments share a block. The readout table describes ONLY the
standalone block on the same 256 public training rows at 3 random initializations.
initial = mean NDCG@10 at initialization. mean = credit with 12 random output
weight perturbations and their negatives. alignment = mean product of centered
credits for the same perturbation between disjoint batches within initialization.
Positive alignment means some directions consistently rank targets better.
priority = mean + sqrt(max(0, alignment)), a heuristic, not a fitted estimate.
Use as evidence alongside task semantics and plans. Check for visible support
shortcuts and zero-start pathways. No direction is retained. High initial scores
need not transfer and a flat response can hide trainable features."""


def alignment(scores):
    """Average over ordered distinct batch pairs, directions and initializations."""
    import torch

    if (
        scores.ndim != 3
        or not scores.is_floating_point()
        or not scores.numel()
        or min(scores.shape[1:]) < 2
        or not torch.isfinite(scores).all()
        or scores.min() < 0
        or scores.max() > 1
    ):
        raise ValueError(
            "Expected finite credits by initialization, batch and direction"
        )
    values = scores.double()
    centered = values - values.mean(dim=2, keepdim=True)
    b = scores.shape[1]
    cross = centered.sum(dim=1).square() - centered.square().sum(dim=1)
    return float(cross.mean() / (b * (b - 1)))


def _profile(task, source, x, y):
    import torch

    initials = []
    responses = []
    for seed in SEEDS:
        torch.random.default_generator.manual_seed(seed)
        net = _engine_build(task, source)
        weight = net.get_parameter(WEIGHT)
        if weight.ndim != 2 or not weight.shape[1]:
            raise ValueError("Expected a linear readout")
        g = torch.Generator().manual_seed(seed + 10000)
        initials.append(agreement.ndcg(net(x.clone()), y))
        by_direction = []
        for _ in range(DIRECTIONS):
            delta = torch.randn(weight.shape, generator=g, dtype=weight.dtype)
            delta /= sqrt(weight.shape[1])
            for w in (weight + delta, weight - delta):
                z = torch.func.functional_call(net, {WEIGHT: w}, (x.clone(),))
                by_direction.append(
                    [
                        agreement.ndcg(a, b)
                        for a, b in zip(z.split(ROWS), y.split(ROWS), strict=True)
                    ]
                )
        responses.append(by_direction)
    scores = torch.tensor(responses, dtype=torch.float64).transpose(1, 2)
    mean = float(scores.mean())
    strength = alignment(scores)
    return {
        "initial": sum(initials) / len(initials),
        "mean": mean,
        "alignment": strength,
        "priority": mean + sqrt(max(0.0, strength)),
    }


def _engine_build(task, source):
    from benchmark.autoresearch import engine

    net = engine.build(task, {"source": source}).eval()
    engine.size(net)
    return net


def measure(task, *, approved_programs):
    """Require prior review of every full standalone source before reading data."""
    import torch

    from benchmark.autoresearch import engine

    if (
        task.suite != "discovery"
        or task.family not in ("gr", "dnn")
        or task.metric != "ndcg@10"
    ):
        raise ValueError("Expected a DNN or GR discovery ranking task")
    programs = {
        key: reserve.compose({"family": task.family}, block, "direct")
        for key, block in matched._pool(task.family)
    }
    if not programs or not all(
        sha256(src.encode()).hexdigest() in approved_programs
        for src in programs.values()
    ):
        raise ValueError(
            "Review and approve the complete source of every direct model first"
        )
    with _isolated(), torch.no_grad():
        x, y = engine.public_data(task.id, "train")
        size = BATCHES * ROWS
        if len(x) < size or len(x) != len(y):
            raise ValueError("Insufficient or mismatched training rows")
        return {
            k: _profile(task, src, x[:size], y[:size]) for k, src in programs.items()
        }


def augment(packet, profile):
    """Only the author sees these signals. The screen and vote stay blind."""
    if (
        packet["stage"] != "adapt"
        or packet["choices"] != matched.menu(packet["family"])
        or profile.keys() != packet["choices"].keys()
    ):
        raise ValueError("Expected a complete author catalogue")
    result = deepcopy(packet)
    result["instructions"] += "\n" + GUIDE
    table = result["readout"] = {}
    for label, row in profile.items():
        if (
            row.keys() != {"initial", "mean", "alignment", "priority"}
            or not all(type(v) is float and isfinite(v) for v in row.values())
            or abs(row["alignment"]) > 0.25 + 1e-12
            or not 0 <= row["initial"] <= 1
            or not 0 <= row["mean"] <= 1
            or row["priority"] != row["mean"] + sqrt(max(0.0, row["alignment"]))
        ):
            raise ValueError("Malformed readout profile")
        table[label] = {k: round(v, 7) for k, v in row.items()}
    return result


def run(task_id, *, draft, author, decide, approved_programs, memory=None):
    """Keep the original six-edit protocol, adding training summaries at adaptation."""
    from benchmark.autoresearch import engine

    def informed(packet):
        table = measure(engine.TASKS[task_id], approved_programs=approved_programs)
        return author(augment(packet, table))

    return matched.run(
        task_id, draft=draft, author=informed, decide=decide, memory=memory
    )
