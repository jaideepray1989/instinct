"""Estimate training signal outside the initial scoring directions of a leader."""

from math import isfinite, sqrt
from statistics import mean

from .. import reserve
from . import authored, diversity, matched, readout

ROWS = 2048
BATCHES = 8
DIRECTIONS = 6
TANGENTS = 12

GUIDE = """The complement table describes adding each candidate to the leader.
At initialization, remove changes the leader already expresses using a projection
built without labels from its scores and local derivatives. Signal is the average
product across distinct training batches of how much the remaining direction
favors the target. Higher positive values indicate repeatable incremental signal.
Negative or near zero is weak evidence. Rank 1 is highest signal. Novelty is the
remaining fraction of the score change's squared length. Novelty alone can be noise.
These are 2048 training rows and 3 initializations, with an open gate for GR.
Neither fitted weights nor new validation outcomes enter the table. The response
of a residual can differ from standalone priority. Check high-signal alternatives
against the plan and code, including less obvious ones, and reject off-topic ones.
A rank is a diagnostic, not a directive. Choose one block as before."""


def _center(x):
    return x - x.mean(dim=-1, keepdim=True)


def _finite(x, dimensions):
    import torch

    return (
        isinstance(x, torch.Tensor)
        and x.ndim == dimensions
        and x.numel() > 0
        and x.is_floating_point()
        and bool(torch.isfinite(x).all())
    )


def basis(response):
    """Orthonormal span of within-row score contrasts, with no label input."""
    import torch

    if not _finite(response, 3) or response.shape[-1] < 2:
        raise ValueError("Expected finite direction, example, item scores")
    x = _center(response.detach().double()).flatten(1).T
    lengths = x.norm(dim=0)
    scaled = x / torch.where(lengths > 0, lengths, torch.ones_like(lengths))
    u, s, _ = torch.linalg.svd(scaled, full_matrices=False)
    return u[:, s > s.max() * 1e-6].contiguous()


def score(parent, changes, targets, space, *, batches=4):
    """Test repeatable target alignment after removing the parent's directions.

    Columns of space span a score subspace over the entire batch of rows.
    Normalize by the size of the original change so a tiny residual is not
    inflated into a strong signal. Neither a sign nor a direction is selected.
    """
    import torch

    if (
        not _finite(parent, 2)
        or parent.shape[1] < 2
        or not _finite(changes, 3)
        or changes.shape[1:] != parent.shape
        or type(batches) is not int
        or batches < 2
        or len(parent) % batches
        or not isinstance(targets, torch.Tensor)
        or targets.shape != (len(parent),)
        or targets.dtype != torch.long
        or targets.min() < 0
        or targets.max() >= parent.shape[1]
        or not isinstance(space, torch.Tensor)
        or space.ndim != 2
        or not space.is_floating_point()
        or space.shape[0] != parent.numel()
        or space.shape[1] > space.shape[0]
        or not torch.isfinite(space).all()
        or any(v.device != parent.device for v in (changes, targets, space))
    ):
        raise ValueError("Inconsistent scores, target indices, batches or subspace")
    q = space.detach().double()
    if not torch.allclose(
        q.T @ q,
        torch.eye(q.shape[1], dtype=q.dtype, device=q.device),
        atol=1e-6,
        rtol=1e-6,
    ):
        raise ValueError("Expected an orthonormal basis")
    delta = _center(changes.detach().double()).flatten(1)
    rms = delta.square().mean(1, keepdim=True).sqrt()
    unit = delta / torch.where(rms > 0, rms, torch.ones_like(rms))
    residual = unit - (unit @ q) @ q.T
    novelty = float(residual.square().mean().clamp(0, 1))
    target = -parent.detach().double().softmax(dim=1)
    target.scatter_add_(1, targets[:, None], torch.ones_like(target[:, :1]))
    response = (residual.view_as(changes) * target).sum(-1)
    parts = response.reshape(len(changes), batches, -1).mean(2)
    cross = parts.sum(1).square() - parts.square().sum(1)
    signal = float(cross.mean() / (batches * (batches - 1)))
    if not isfinite(signal) or not isfinite(novelty):
        raise ValueError("Nonfinite projection")
    return {"signal": signal, "novelty": novelty}


def _leader(task, source, x, seed):
    import torch

    torch.random.default_generator.manual_seed(seed)
    model = readout._engine_build(task, source)
    logits = _center(model(x.clone()).double())
    expected = 16 if task.family == "dnn" else 64
    if logits.shape != (len(x), expected) or not _finite(logits, 2):
        raise ValueError("Invalid parent scores")
    directions = [logits.detach()]
    rng = torch.Generator().manual_seed(seed + 20000)
    for _ in range(TANGENTS):
        # Rebuild the graph because each Hessian-vector product frees it.
        values = _center(model(x.clone()).double())
        u = torch.randn(values.shape, generator=rng, dtype=values.dtype)
        directions.append(diversity._response(model, values, u).detach())
    return logits.detach(), basis(torch.stack(directions))


def _changes(task, source, x, seed, logits):
    import torch

    torch.random.default_generator.manual_seed(seed)
    net = readout._engine_build(task, source)
    probe = x[:8].clone()
    if not torch.allclose(
        _center(net(probe).double()), logits[:8], rtol=1e-4, atol=1e-5
    ):
        raise ValueError("Residual does not start at the supplied parent")
    # For GR, inspect the branch with unit gate. Any item-independent
    # normalization constant in the joint log scores disappears on centering.
    branch = net.correction.pointer if task.family == "gr" else net.correction
    w = branch.readout.weight
    rng = torch.Generator().manual_seed(seed + 10000)
    out = []
    for _ in range(DIRECTIONS):
        delta = torch.randn(w.shape, generator=rng, dtype=w.dtype) / sqrt(w.shape[1])
        for value in (w + delta, w - delta):
            change = torch.func.functional_call(
                branch, {"readout.weight": value}, (x.clone(),)
            )
            out.append(change)
    return torch.stack(out)


def programs(state):
    """Return full source for independent review before any local execution."""
    return {
        key: reserve.compose(state, block, "residual")
        for key, block in matched._pool(state["family"])
    }


def measure(task, state, *, approved_programs):
    """Inspect only operator-approved code on public training rows."""
    import torch

    from benchmark.autoresearch import engine

    if (
        task.family not in ("dnn", "gr")
        or task.suite != "discovery"
        or task.metric != "ndcg@10"
        or state["through"] != 6
        or state["family"] != task.family
        or state["problem"] != task.problem
        or state["metric"] != task.metric
        or not 2 <= state["leader"]["trial"] <= 6
    ):
        raise ValueError("Expected the matching four-edit ranking history")
    parent = state["leader"]["source"]
    options = programs(state)
    if not options or not all(
        authored.digest(src) in approved_programs for src in [parent, *options.values()]
    ):
        raise ValueError(
            "Approve the leader and all complete residual sources before execution"
        )
    measurements = {key: [] for key in options}
    with diversity._isolated():
        x, y = engine.public_data(task.id, "train")
        if (
            len(x) < ROWS
            or len(y) != len(x)
            or tuple(x.shape[1:]) != tuple(state["input"])
        ):
            raise ValueError("Expected matching training rows")
        x, y = x[:ROWS], y[:ROWS]
        for seed in readout.SEEDS:
            logits, space = _leader(task, parent, x, seed)
            with torch.no_grad():
                for key, source in options.items():
                    changes = _changes(task, source, x, seed, logits)
                    measurements[key].append(
                        score(logits, changes, y, space, batches=BATCHES)
                    )
    report = {
        k: {field: mean(r[field] for r in rows) for field in ("signal", "novelty")}
        for k, rows in measurements.items()
    }
    for rank, key in enumerate(
        sorted(report, key=lambda k: (-report[k]["signal"], k)), 1
    ):
        report[key]["rank"] = rank
    return report


def augment(packet, direct, conditional):
    """Add diagnostics at adaptation only. Never identify the evidence arm to judges."""
    result = readout.augment(packet, direct)
    if conditional.keys() != packet["choices"].keys():
        raise ValueError("Incomplete complement table")
    for values in conditional.values():
        if (
            values.keys() != {"signal", "novelty", "rank"}
            or type(values["rank"]) is not int
            or not all(
                type(values[k]) is float and isfinite(values[k])
                for k in ("signal", "novelty")
            )
            or not 0 <= values["novelty"] <= 1
        ):
            raise ValueError("Invalid complement table")
    result["instructions"] += "\n" + GUIDE
    cols = result["complement"] = {}
    for i, k in enumerate(
        sorted(conditional, key=lambda k: (-conditional[k]["signal"], k)), 1
    ):
        v = conditional[k]
        if v["rank"] != i:
            raise ValueError("Incorrect rank")
        cols[k] = {
            "signal": round(v["signal"], 9),
            "novelty": round(v["novelty"], 6),
            "rank": i,
        }
    return result


def run(task_id, *, draft, author, decide, approved_programs, memory=None):
    """Pass both training summaries to a matched author before blind screening."""
    from benchmark.autoresearch import engine

    def informed(packet):
        task = engine.TASKS[task_id]
        conditional = measure(
            task, packet["state"], approved_programs=approved_programs
        )
        direct = readout.measure(task, approved_programs=approved_programs)
        return author(augment(packet, direct, conditional))

    return matched.run(
        task_id, draft=draft, author=informed, decide=decide, memory=memory
    )
