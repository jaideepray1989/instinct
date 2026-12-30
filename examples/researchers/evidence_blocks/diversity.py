"""Compare how reviewed DNN and GR programs behave before any fitting."""

import random
from contextlib import contextmanager
from itertools import combinations

_SEEDS = (712, 913, 1579)
_LAYOUTS = {"dnn": ((16, 8), 16), "gr": ((12, 20), 64)}


@contextmanager
def _isolated():
    """The CPU researcher should not change the next experiment's randomness."""
    import numpy as np
    import torch

    py_rng, np_rng = random.getstate(), np.random.get_state()
    try:
        with (
            torch.random.fork_rng(devices=[]),
            torch.inference_mode(False),
            torch.enable_grad(),
        ):
            yield
    finally:
        random.setstate(py_rng)
        np.random.set_state(np_rng)


def _response(net, logits, direction):
    """Return J Jᵀu / ‖Jᵀu‖ for the Jacobian of row-centered logits.

    This is the first-order response to a unit parameter perturbation along
    the gradient of a random projection u. Differentiating its norm with
    respect to u avoids forming J or changing the model's weights.
    """
    import torch

    if not logits.requires_grad:
        return torch.zeros_like(logits)
    params = [p for p in net.parameters() if p.requires_grad]
    u = direction.detach().requires_grad_()
    grads = torch.autograd.grad(
        logits, params, grad_outputs=u, create_graph=True, allow_unused=True
    )
    squared = sum(g.double().square().sum() for g in grads if g is not None)
    if squared == 0:
        return torch.zeros_like(logits)
    if not torch.isfinite(squared):
        raise ValueError("Nonfinite contrast gradient")
    (response,) = torch.autograd.grad(squared.sqrt(), u)
    if not torch.isfinite(response).all():
        raise ValueError("Nonfinite contrast response")
    return response


def _measure(task, source, x, width):
    import numpy as np
    import torch

    from benchmark.autoresearch import engine

    outputs, updates = [], []
    for seed in _SEEDS:
        random.seed(seed)
        np.random.seed(seed)
        torch.random.default_generator.manual_seed(seed)
        net = engine.build(task, {"source": source}).eval()
        elements = sum(engine.size(net))
        raw = net(x.clone())
        if (
            not torch.is_tensor(raw)
            or raw.shape != (len(x), width)
            or not raw.is_floating_point()
            or not torch.isfinite(raw).all()
        ):
            raise ValueError("Expected finite ranking scores of the correct shape")
        z = raw.double()
        if task.family == "gr" and not torch.allclose(
            z.logsumexp(1), z.new_zeros(len(x)), atol=1e-5
        ):
            raise ValueError("Expected normalized GR log probabilities")
        contrast = z - z.mean(1, keepdim=True)
        outputs.append(contrast.detach())
        # Draw the same independent projection for every program at this seed.
        direction = torch.randn(
            z.shape, generator=torch.Generator().manual_seed(seed + 1), dtype=z.dtype
        )
        updates.append(_response(net, contrast, direction))
    z, response = torch.stack(outputs), torch.stack(updates)
    logp = z.log_softmax(-1)
    info = {
        "elements": elements,
        "entropy_nats": -(logp.exp() * logp).sum(-1).mean().item(),
        "rms_contrast": z.square().mean().sqrt().item(),
        "rms_update": response.square().mean().sqrt().item(),
    }
    return info, logp, response


def profile(task, sources: dict[str, str]) -> dict:
    """Measure behavioral diversity on the first 32 unlabeled training rows.

    Only supply trusted local Python. The report includes mean Jensen-Shannon
    divergence in nats, top-item disagreement and the distance between the
    two update responses divided by the sum of their norms (zero if both are
    flat). These summaries use three matched initializations. They measure
    local behavior. Equal responses on this probe cannot establish that
    two algorithms are equivalent or predict accuracy.
    """
    import math

    import torch

    from benchmark.autoresearch import engine

    if task.family not in _LAYOUTS or not sources:
        raise ValueError("Expected DNN or GR candidates")
    if any(not isinstance(name, str) or not name.strip() for name in sources):
        raise ValueError("Expected nonempty program names")
    shape, width = _LAYOUTS[task.family]
    models, logp, response = {}, {}, {}
    with _isolated():
        x = engine.public_data(task.id, "train")[0][:32]
        if tuple(x.shape[1:]) != shape or not len(x) or not torch.isfinite(x).all():
            raise ValueError("Invalid public training inputs")
        for name in sorted(sources):
            models[name], logp[name], response[name] = _measure(
                task, sources[name], x, width
            )
            if not all(math.isfinite(v) for v in models[name].values()):
                raise ValueError("Nonfinite summary")
    pairs = []
    for left, right in combinations(models, 2):
        p, q = logp[left], logp[right]
        if torch.equal(p, q):
            js = 0.0
        else:
            mix = torch.logaddexp(p, q) - math.log(2)
            kl_sum = p.exp() * (p - mix) + q.exp() * (q - mix)
            js = kl_sum.sum(-1).mean().item() / 2
        a, b = response[left], response[right]
        scale = a.norm() + b.norm()
        relative = ((a - b).norm() / scale).item() if scale else 0.0
        if not math.isfinite(relative) or not math.isfinite(js):
            raise ValueError("Nonfinite comparison")
        disagree = p.argmax(-1) != q.argmax(-1)
        pairs.append(
            {
                "left": left,
                "right": right,
                "top1_disagreement": disagree.double().mean().item(),
                "mean_js": max(0.0, js),
                "relative_update": min(relative, 1.0),
            }
        )
    return {"models": models, "pairs": pairs}
