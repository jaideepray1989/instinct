"""Export the development set and model code without the generator or saved results."""

import inspect
import json
from pathlib import Path

import numpy as np
import torch

from . import reference, research
from .engine import (
    BATCH,
    BUDGET,
    MAX_PARAMETERS,
    MAX_SECONDS,
    OWNERS,
    VALIDATION,
    language,
    public_data,
    recsys,
    search,
    structured,
    vision,
)


def starter(task):
    owner = OWNERS[task.id]
    if task.suite in research.SUITES:
        return owner.starter(task)
    code = [
        "import torch",
        "from torch import nn",
        "from torch.nn import functional as F",
    ]
    if (
        owner is search
        and task.slug in search.ORIGINAL
        and task.slug not in search.MODELS
    ):
        owner = search.ORIGINAL[task.slug]
    if owner is search:
        _, _, model = inspect.getsource(search).partition("# Participant model")
        code.append(model.strip())
        constructor = "construct(task, config)"
    elif task.policy.plateau:
        # Ship the implementation of the architecture without workload generation.
        _, marker, model = inspect.getsource(owner).partition("# Participant model")
        if not marker:
            raise ValueError(f"Missing participant model for {task.id}")
        code.extend(
            ("import math", model.strip().replace("def build(", "def _construct("))
        )
        constructor = "_construct(task, config)"
    elif owner is language:
        for name in ("MEMORY", "CODE"):
            table = getattr(owner, name)
            meta = {task.slug: table[task.slug][:2]} if task.slug in table else {}
            code.append(f"{name} = {meta!r}")
        code.append(inspect.getsource(language.PrefixModel))
        constructor = "PrefixModel(task, config)"
    elif owner is recsys:
        cls = recsys.Catalog if task.family == "gr" else recsys.Ranker
        if cls is recsys.Ranker:
            code.append(f"_INPUTS = { {task.slug: recsys._INPUTS[task.slug]}!r}")
        code.append(inspect.getsource(cls))
        constructor = f"{cls.__name__}(task, config)"
    elif owner is structured:
        cls = structured._BUILDERS[task.slug]
        code.extend([inspect.getsource(structured._mlp), inspect.getsource(cls)])
        constructor = f"{cls.__name__}(**config)"
    else:
        code.extend(
            inspect.getsource(cls)
            for cls in vars(vision).values()
            if inspect.isclass(cls) and cls.__module__ == vision.__name__
        )
        code.append(
            inspect.getsource(vision.build).replace("def build(", "def make_vision(")
        )
        constructor = "make_vision(task, config)"
    code.append(
        f"def build(task):\n    config = {task.baseline!r}\n    return {constructor}\n"
    )
    return "\n\n".join(code)


def export(task, folder, *, include_plateau=False, classic=False, paired=False):
    # A paired round allows exactly one measurement per factorial cell.
    factorial = paired and task.suite == "interactions"
    if include_plateau:
        from .plateau import record

        prior = record(task)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    tx, ty = public_data(task.id, "train")
    vx, vy = public_data(task.id, "val")
    np.savez_compressed(
        folder / "data.npz",
        train_x=tx.numpy(),
        train_y=ty.numpy(),
        val_x=vx.numpy(),
        val_y=vy.numpy(),
    )
    metadata = {
        k: getattr(task, k)
        for k in (
            "id",
            "suite",
            "track",
            "family",
            "slug",
            "title",
            "problem",
            "choices",
            "baseline",
            "steps",
            "lr",
            "metric",
        )
    }
    metadata.update(research.instructions(task))
    if task.suite == "discovery":
        del metadata["choices"], metadata["baseline"]
    with torch.no_grad():
        shape = OWNERS[task.id].build(task, task.baseline).eval()(tx[:4]).shape
    metadata.update(
        input=list(tx.shape[1:]),
        output=list(shape[1:]),
        dtype=str(tx.dtype),
        batch=BATCH,
        validation_seeds=VALIDATION,
        trial_limit=len(research.ARMS) if factorial else BUDGET,
        max_elements=MAX_PARAMETERS,
        cpu_seconds=MAX_SECONDS,
    )
    if include_plateau:
        metadata["plateau"] = {
            "trials": prior["trials"],
            "incumbent": prior["lock"]["selected"],
            "remaining": BUDGET - len(prior["trials"]),
        }
    hard = task.suite == "discovery" and not classic
    if hard:
        from . import challenge

        metadata.update(challenge.description(task))
        model = challenge.start(task)["trials"][1]["candidate"]["source"]
    else:
        model = starter(task)
    (folder / "task.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (folder / "model.py").write_text(model)
    objective = "Maximize" if task.metric in ("ndcg@10", "accuracy") else "Minimize"
    target = f"{objective} {task.metric}."
    if task.track == "perf":
        limit = "0.02 absolute" if objective == "Maximize" else "5% relative"
        target = f"Minimize parameter and buffer elements. The mean {task.metric} may worsen by at most {limit}."
    proposal = (
        "Submit either a complete choice dictionary or a self-contained revision of "
        "`model.py` for operator review."
    )
    if task.suite == "diagnosis":
        proposal = (
            "Before any edit, use `diagnose --cause KEY --evidence TEXT` with a cause "
            "from task.json. Inspect the first-batch activations, gradient norms, data and "
            "starter losses. The evaluator scores diagnosis and repair separately. "
            "Submit a complete choice dictionary for one registered adapter per edit. "
            "Solving requires the right cause, the isolating repair and a confirmed gain."
        )
    elif task.suite == "discovery":
        proposal = (
            "Design a new trainable model. Submit a self-contained revision of `model.py` "
            "with build(task) for operator review. Architecture edits only."
        )
    elif task.suite == "interactions":
        from .judge import refit_count

        proposal = (
            "Before any edit, use `predict --effect LABEL --evidence TEXT`. Choose synergy, "
            "additive or antagonism for the direction-adjusted contrast AB − A − B + base. "
            "Measure the three remaining combinations with complete choice dictionaries. "
            f"The evaluator uses {refit_count(task)} paired refits per arm on each of two private packs. "
            "A prediction is scored only if both 95% intervals support the same category. "
            "The practical threshold is 1% of starter loss or 0.002 NDCG."
        )
    if task.family == "sets":
        proposal += " Keep predictions invariant to row permutations."
    if task.family == "gr":
        proposal += (
            " Return normalized joint log probabilities over 8 groups and 8 slots."
        )
    if hard:
        proposal += " " + challenge.instructions(task)
    budget = (
        f"The first two of {BUDGET} trials are fixed. You may test up to {BUDGET - 2} new architectures."
        if hard
        else f"The evaluator runs {BUDGET} trials including the unchanged baseline."
    )
    if factorial:
        budget = (
            f"This paired round has {len(research.ARMS)} trials including the unchanged baseline. "
            "Measure each remaining combination once. An invalid edit prevents a complete result."
        )
    if paired:
        selection = "The evaluator locks the best eligible validation trial before the final refit."
    else:
        selection = "Choose one eligible trial, including the option to keep the baseline, before the final refit."
    rival = ""
    if task.suite in reference.SUITES and not paired:
        rival = (
            "The evaluator also refits an undisclosed design that had the best validation result "
            "in a\ncomplete screen of the choices. The score is your share of its gain over the "
            "starter.\n"
        )
    (folder / "TASK.md").write_text(
        f"""# {task.title}

{task.problem}

**Objective** · {target}

{budget} Each architecture trains
from scratch with AdamW at {task.lr}, weight decay 0.01 and gradient norm clipping at 1.
There are {task.steps} updates on batches of {BATCH} sampled with replacement, one CPU thread,
{MAX_SECONDS} CPU seconds per fit and at most {MAX_PARAMETERS:,} parameter and buffer elements.
The loss is {"mean squared error" if task.metric == "rmse" else "cross entropy on logits"}.
Each trial uses the same two validation seeds. Invalid or duplicate proposals use a slot.

Review `task.json`, `model.py` and the train/validation arrays in `data.npz`.
Before each trial, describe the expected effect and the observation that would change your mind.
{proposal}
Preserve the model family and input, output and resource constraints.
Use only the supplied training data for fitting. Validation labels are for evaluation only.
No external files, network, answer lookups, simulator rules or changes to the evaluator.
{selection}
{rival}""",
        encoding="utf-8",
    )

    if include_plateau:
        with (folder / "TASK.md").open("a", encoding="utf-8") as handle:
            handle.write(
                "\n## Resume the search\n\n"
                "The plateau field of `task.json` contains four measured trials. "
                "Four trials remain. Compare your result to the listed incumbent. "
                "Size changes must preserve quality against both the starter and the incumbent on validation and test. "
                "Choose one eligible trial explicitly before the final refit.\n"
            )
