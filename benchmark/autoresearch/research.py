"""Pre-edit commitments and analysis for controlled architecture experiments."""

from statistics import mean

import torch
from torch.nn import functional as F

from . import engine, scoring

SUITES = ("diagnosis", "discovery", "interactions")
EFFECTS = ("synergy", "additive", "antagonism")
ARMS = ("base", "B", "A", "AB")  # itertools.product changes the last axis first.


def diagnostics(task):
    """A reproducible first-batch probe of the starter, before clipping or updates."""
    x, y = engine.public_data(task.id, "train")
    seed = engine.VALIDATION[0]
    idx = torch.randint(
        len(y), (engine.BATCH,), generator=torch.Generator().manual_seed(seed + 38091)
    )
    layers = {}

    def capture(name):
        def hook(layer, inputs, out):
            if isinstance(out, tuple):
                out = out[0]
            if isinstance(out, torch.Tensor):
                a = out.detach().float()
                layers[name] = {
                    "shape": list(a.shape),
                    "std": a.std(unbiased=False).item(),
                    "zero_fraction": (a == 0).float().mean().item(),
                }

        return hook

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = engine.build(task, {"config": task.baseline}).train()
        modules = {n: m for n, m in net.named_modules() if n and not list(m.children())}
        handles = [m.register_forward_hook(capture(n)) for n, m in modules.items()]
        try:
            pred = net(x[idx])
            loss = (
                F.mse_loss(pred, y[idx])
                if task.metric == "rmse"
                else F.cross_entropy(pred, y[idx])
            )
            loss.backward()
        finally:
            for handle in handles:
                handle.remove()
        for n, row in layers.items():
            grads = [
                p.grad.detach().square().sum().item()
                for p in modules[n].parameters()
                if p.grad is not None
            ]
            row["gradient_norm"] = sum(grads) ** 0.5 if grads else None
        return {"seed": seed, "loss": loss.item(), "layers": layers}


def instructions(task):
    if task.suite == "diagnosis":
        return {
            "causes": engine.OWNERS[task.id].options(task),
            "first_batch": diagnostics(task),
        }
    if task.suite == "interactions":
        return {"effects": EFFECTS, "axes": list(task.choices)}
    return {}


def validate_prediction(task, prediction):
    if task.suite not in ("diagnosis", "interactions"):
        raise ValueError("This task does not accept predictions")
    options = (
        engine.OWNERS[task.id].options(task) if task.suite == "diagnosis" else EFFECTS
    )
    if not isinstance(prediction, dict) or prediction.get("choice") not in options:
        raise ValueError(
            f"Record a prediction before editing. Choose from {', '.join(options)}"
        )
    if (
        not isinstance(prediction.get("evidence"), str)
        or not prediction["evidence"].strip()
    ):
        raise ValueError("Cite a concrete observation supporting your prediction")


def predict(run, choice, evidence):
    if "lock" in run or "prediction" in run or len(run["trials"]) != 1:
        raise ValueError(
            "Commit exactly one prediction between the starter and the first edit"
        )
    prediction = {"choice": choice, "evidence": evidence}
    validate_prediction(engine.recorded_task(run["task"]), prediction)
    run["prediction"] = prediction


def check_trial(task, candidate):
    if task.suite == "discovery" and "source" not in candidate:
        raise ValueError("Discovery requires a reviewed architecture implementation")
    if task.suite == "diagnosis" and "config" not in candidate:
        raise ValueError("Use the registered single-branch adapters for Diagnosis")
    if task.suite == "interactions" and "config" not in candidate:
        raise ValueError("Use only the two registered architecture axes")


def arms(task, run):
    rows = [r for r in run["trials"] if "error" not in r]
    by_arm = {}
    for arm, config in zip(ARMS, task.grid(), strict=True):
        found = [r for r in rows if r["candidate"] == {"config": config}]
        if len(found) != 1:
            raise ValueError(
                "Measure all four combinations exactly once before locking"
            )
        by_arm[arm] = found[0]
    if len(rows) != len(by_arm):
        raise ValueError("Unexpected factorial trial")
    return by_arm


def check_session(task, run):
    if task.suite in ("diagnosis", "interactions"):
        validate_prediction(task, run.get("prediction"))
    if task.suite == "interactions":
        arms(task, run)
    if task.suite in ("diagnosis", "discovery"):
        successes = [r for r in run["trials"][1:] if "error" not in r]
        if not successes:
            raise ValueError("Measure at least one architectural edit before locking")
        for row in successes:
            check_trial(task, row["candidate"])


def diagnosis_result(task, run, result):
    answer = engine.OWNERS[task.id].answer(task)
    correct = answer == run["prediction"]["choice"]
    selected = run["trials"][run["lock"]["selected"] - 1]["candidate"]
    repaired = selected == {"config": engine.OWNERS[task.id].repair(task)}
    return {
        "cause": answer,
        "correct": correct,
        "repaired": repaired,
        "solved": correct and repaired and result["assessment"]["confirmed"],
    }


def contrast(task, values):
    """On a higher-is-better scale, AB minus the sum of the two main effects."""
    sign = -1 if task.metric in ("rmse", "nll") else 1
    pairs = [
        sign * (ab - a - b + base)
        for base, b, a, ab in zip(*(values[k] for k in ARMS), strict=True)
    ]
    threshold = scoring.minimum(task, mean(values["base"]), 1, 1)
    effect = mean(pairs)
    direction = (
        "synergy"
        if effect >= threshold
        else "antagonism"
        if effect <= -threshold
        else "additive"
    )
    lo, hi = scoring.paired_interval(pairs)
    supported = (
        lo >= threshold or hi <= -threshold or (-threshold < lo and hi < threshold)
    )
    joint = sign * mean(values["AB"]) - max(sign * mean(values[k]) for k in ("A", "B"))
    return {
        "contrast": effect,
        "paired": pairs,
        "interval": [lo, hi],
        "threshold": threshold,
        "effect": direction,
        "supported": supported,
        "joint_over_best_single": joint,
    }


def interaction_verdict(choice, *tests):
    """Award a label only if every supplied interval supports the same region."""
    if not tests:
        raise ValueError("Missing interaction measurements")
    agree = len({t["effect"] for t in tests}) == 1
    resolved = agree and all(t["supported"] for t in tests)
    return {
        "effect": tests[0]["effect"] if resolved else None,
        "correct": choice == tests[0]["effect"] if resolved else None,
        "reason": "disagreement"
        if not agree
        else "supported"
        if resolved
        else "uncertain",
    }


def interaction_result(task, run, values):
    val = {
        k: [fit["score"] for fit in row["validation"]["fits"]]
        for k, row in arms(task, run).items()
    }
    test = contrast(task, values)
    return {
        "scores": values,
        "validation": contrast(task, val),
        "test": test,
        "correct": interaction_verdict(run["prediction"]["choice"], test)["correct"],
    }


def refit_arms(task, run, result, test, seeds):
    values = {}
    for name, row in arms(task, run).items():
        if row["trial"] == 1:
            values[name] = result["baseline"]
        elif row["trial"] == result["selected"]:
            values[name] = result["final"]
        else:
            model = engine.evaluate(task, row["candidate"], seeds, test)
            if any(model[k] != row["validation"][k] for k in ("parameters", "buffers")):
                raise ValueError("Refit changed an ablation's size")
            result["refit_cpu_seconds"] += sum(r["cpu_seconds"] for r in model["fits"])
            values[name] = [r["score"] for r in model["fits"]]
    return interaction_result(task, run, values)
