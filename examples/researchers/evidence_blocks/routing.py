"""Jointly train Max's untested sixth proposal and the top screened alternative.

Both programs are trusted code. The combination rule is researcher infrastructure,
shared by the independent and memory arms. No observations reach the memory API.
"""

from copy import deepcopy
from functools import partial
from textwrap import indent

from .. import agent
from . import authored, contrast

# These papers motivate the combination, not the local features or its efficacy.
REFERENCES = {
    "dnn": ("ds-senn-local", "ds-utility-blend"),
    "gr": ("gh-repeat-gate",),
}

_DNN = """# Confidence and disagreement do not depend on the order of the slate.
p, q = a.detach().softmax(-1), b.detach().softmax(-1)
summaries = torch.stack((
    p.amax(-1), q.amax(-1),
    p.square().sum(-1), q.square().sum(-1),
    (p - q).abs().sum(-1),
), -1)
return self.route(summaries)"""

_GR = """groups, slots, values = x.split((8, 8, 4), -1)
repeat = lambda ids: (ids @ ids.transpose(1, 2)).mean(-1, keepdim=True)
events = torch.cat((values, repeat(groups), repeat(slots)), -1)
attention = self.attend(events).softmax(1)
return self.route((attention * events).sum(1))"""

_UTILITIES = """a = a - a.mean(-1, keepdim=True)
b = b - b.mean(-1, keepdim=True)
weights = self.weights(x, a, b)
return weights[:, :1] * a + weights[:, 1:] * b"""

_DISTRIBUTIONS = """log_w = self.scores(x, a, b).log_softmax(-1)
return torch.logaddexp(
    log_w[:, :1] + a.log_softmax(-1),
    log_w[:, 1:] + b.log_softmax(-1),
)"""


def compose(family, primary, alternative, *, mode="adaptive"):
    """Build one model. Never embed unreviewed researcher output here."""
    if family not in REFERENCES or mode not in ("fixed", "adaptive"):
        raise ValueError("Expected DNN or GR and fixed or adaptive mixing")
    if agent.program_key(primary) == agent.program_key(alternative):
        raise ValueError("The two experts must differ")
    init = ""
    score = "return a.new_zeros((len(a), 2))"
    if mode == "adaptive":
        width = 5 if family == "dnn" else 6
        if family == "gr":
            init = "self.attend = nn.Linear(6, 1, bias=False)\n"
        init += f"""self.route = nn.Linear({width}, 2)
nn.init.zeros_(self.route.weight)
nn.init.zeros_(self.route.bias)"""
        score = _DNN if family == "dnn" else _GR
    predict = _UTILITIES if family == "dnn" else _DISTRIBUTIONS
    return f"""def build(task):
    import torch
    from torch import nn

    def primary():
{indent(primary.strip(), "        ")}
        return build(task)

    def alternative():
{indent(alternative.strip(), "        ")}
        return build(task)

    class RoutedRanker(nn.Module):
        def __init__(self):
            super().__init__()
            self.base = primary()
            self.branch = alternative()
{indent(init, "            ")}

        def scores(self, x, a, b):
{indent(score, "            ")}

        def weights(self, x, a, b):
            return self.scores(x, a, b).softmax(-1)

        def forward(self, x):
            a, b = self.base(x), self.branch(x)
{indent(predict, "            ")}

    return RoutedRanker()
"""


def probe(task, source):
    """Check trusted graphs on training inputs without labels or parameter updates."""
    import torch

    from benchmark.autoresearch import engine

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(712)
        x = engine.public_data(task.id, "train")[0][:16].clone()
        net = engine.build(task, {"source": source}).eval()
        parameters, buffers = engine.size(net)
        z = net(x)
        width = 16 if task.family == "dnn" else 64
        if z.shape != (len(x), width) or not torch.isfinite(z).all():
            raise ValueError("Invalid joint predictions")
        if task.family == "gr" and not torch.allclose(
            z.logsumexp(1), z.new_zeros(len(x)), atol=1e-5
        ):
            raise ValueError("Expected a normalized item distribution")
        direction = torch.randn_like(z)
        ((z - z.mean(1, keepdim=True)) * direction).mean().backward()
        gradients = {}
        for name in ("base", "branch", "route"):
            if not hasattr(net, name):
                continue
            grads = [
                p.grad for p in getattr(net, name).parameters() if p.grad is not None
            ]
            if not grads or not all(torch.isfinite(g).all() for g in grads):
                raise ValueError(f"Missing or nonfinite gradient for {name}")
            gradients[name] = max(g.abs().max().item() for g in grads)
            # Identical initial predictions give the mixing weight zero gradient.
            # Both experts can still learn and then disagree on later batches.
            if name != "route" and gradients[name] == 0:
                raise ValueError(f"No ranking gradient for {name}")
        return {"parameters": parameters, "buffers": buffers, "gradients": gradients}


def choose(task, bank, state, final, *, decide, mode="adaptive"):
    """Rank once, then pair the original plan with the best eligible alternative."""
    if mode not in ("adaptive", "fixed"):
        raise ValueError("Unknown routing mode")
    if (
        state["family"] != task.family
        or state["problem"] != task.problem
        or state["metric"] != "ndcg@10"
        or task.family not in REFERENCES
    ):
        raise ValueError("Expected a matching slate or retrieval task")
    _, review = authored.choose(task, bank, state, final, decide=decide)
    log = {"mode": mode, "action": "keep", "original": review}
    if "review" not in review:
        return tuple(final), dict(log, reason=review["reason"])
    ranking = [review["labels"][key] for key in review["review"]["order"]]
    name = next(option for option in ranking if option != "backup")
    picked = bank.candidates[name]
    proof = deepcopy(picked["grounding"])
    lead, backup = final
    combined = compose(task.family, backup["source"], picked["source"], mode=mode)
    if agent.program_key(combined) in {
        *state["programs"],
        agent.program_key(lead["source"]),
    }:
        return tuple(final), dict(log, reason="Duplicate combination")
    try:
        checks = probe(task, combined)
    except (
        ValueError,
        RuntimeError,
        TimeoutError,
        SyntaxError,
        TypeError,
        AttributeError,
        IndexError,
    ) as exc:
        return tuple(final), dict(log, reason=f"Composition failed checks: {exc}")
    route = {
        "mode": mode,
        "components": [
            authored.digest(backup["source"]),
            authored.digest(picked["source"]),
        ],
        "sha256": authored.digest(combined),
        "references": list(REFERENCES[task.family]),
        "partner": name,
        "rank": ranking.index(name) + 1,
    }
    log.update(action="combine", routing=route, probe=checks, component_grounding=proof)
    hypothesis = "Conditional weighting" if mode == "adaptive" else "Equal weighting"
    return (
        lead,
        {
            "source": combined,
            "hypothesis": f"{hypothesis} may improve the original sixth proposal when the two architectures disagree. Partner hypothesis: "
            + picked["plan"]["change"],
            "idea": mode + " mixture with " + name,
            "grounding": {"routing": deepcopy(route), "component": deepcopy(proof)},
        },
    ), log


def run(
    task_id, *, draft, author, decide, approved_sources=(), memory=None, mode="adaptive"
):
    """Run six edits with trusted drafts and reviewed operator source digests."""
    if mode not in ("adaptive", "fixed"):
        raise ValueError("Unknown routing mode")
    trusted = frozenset(approved_sources)

    def finish(task, state, opening, pair, log, first):
        bank, evidence = contrast.prepare(
            task,
            state,
            opening,
            pair,
            author=author,
            decide=decide,
            approved_sources=trusted,
            memory=memory,
        )
        log["evidence"] = deepcopy(evidence)
        return bank

    return authored._session(
        task_id, draft, None, finish, decide, selector=partial(choose, mode=mode)
    )
