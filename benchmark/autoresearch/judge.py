"""Evaluator-owned transfer sets. Keep the pack and scoring process off the agent machine."""

import hashlib
import json
import secrets
from pathlib import Path

import numpy as np
import torch

from . import reference, research, scoring
from .engine import (
    REFITS,
    TASKS,
    VALIDATION,
    archive_id,
    compare,
    draw,
    evaluate,
    public_data,
    retired_task,
)
from .study import check_lock, digest, fingerprint


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def refit_count(task):
    """The evaluator budget is fixed before drawing workloads or scoring."""
    if task.suite == "interactions":
        from .interactions import REFIT_COUNT

        return REFIT_COUNT
    return len(REFITS)


def provision(folder, tasks=None):
    """Create immutable test draws before a competition. Never reuse development packs."""
    folder = Path(folder).resolve()
    if folder.is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("Private packs must live outside the checkout")
    folder.mkdir(parents=True, exist_ok=False, mode=0o700)
    manifest = {}
    for task in TASKS.values() if tasks is None else tasks:
        if not task.policy.private:
            continue
        seed = secrets.randbits(32)
        seeds = set()
        while len(seeds) < refit_count(task):
            value = secrets.randbits(31)
            if value not in VALIDATION:
                seeds.add(value)
        x, y = draw(task, "test", seed)
        path = folder / (task.id + ".npz")
        np.savez_compressed(path, x=x.numpy(), y=y.numpy())
        manifest[task.id] = {
            "seed": seed,
            "seeds": sorted(seeds),
            "protocol": fingerprint(task),
            "examples": len(y),
            "sha256": sha(path),
        }
    (folder / "manifest.json").write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + "\n"
    )
    return digest(manifest)


def private_data(task, folder):
    if not folder:
        raise ValueError(f"The {task.suite} suite requires a private pack")
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text())
    # Keep old evaluator-owned packs readable without renaming or modifying them.
    key = task.id if task.id in manifest else archive_id(task)
    if key not in manifest:
        raise ValueError(f"Private pack has no workload for {task.id}")
    info = manifest[key]
    path = folder / (key + ".npz")
    if info["protocol"] != fingerprint(task) or sha(path) != info["sha256"]:
        raise ValueError("Pack does not match this task or has been modified")
    if task.suite == "interactions":
        seeds = info["seeds"]
        if (
            len(seeds) != refit_count(task)
            or len(set(seeds)) != len(seeds)
            or set(seeds).intersection(VALIDATION)
        ):
            raise ValueError("Expected the registered distinct interaction refits")
    with np.load(path, allow_pickle=False) as inputs:
        data = torch.from_numpy(inputs["x"]), torch.from_numpy(inputs["y"])
    return data, info["seeds"], digest(manifest)


def score(run, folder=None, reviewed=False, *, profile=False):
    task = check_lock(run)
    if task is retired_task(run["task"]):
        raise ValueError(
            "This session used a retired task version and has saved refits"
        )
    if "plateau" in run:
        from .plateau import check_prefix

        check_prefix(run)
    selected = run["lock"]["selected"]
    candidate = run["trials"][selected - 1]["candidate"]
    if "source" in candidate and not reviewed:
        raise ValueError(
            "Only evaluator-reviewed Python can run in the scoring environment"
        )
    if task.policy.private:
        test, seeds, pack = private_data(task, folder)
    else:
        test, seeds, pack = public_data(task.id, "test"), REFITS, None
    baseline = evaluate(task, {"config": task.baseline}, seeds, test)
    final = baseline if selected == 1 else evaluate(task, candidate, seeds, test)
    if (final["parameters"], final["buffers"]) != tuple(
        run["trials"][selected - 1]["validation"][k] for k in ("parameters", "buffers")
    ):
        raise ValueError("Refit changed the submitted architecture size")
    paired = [
        compare(task, a, b)["quality_gain"]
        for a, b in zip(baseline["fits"], final["fits"], strict=True)
    ]
    # Validation reports training seeds. Private test seeds stay with the evaluator.
    result = {
        "task": task.id,
        "commitment": run["commitment"],
        "pack": pack,
        "selected": selected,
        "metric": task.metric,
        "track": task.track,
        "examples": len(test[1]),
        "baseline": [r["score"] for r in baseline["fits"]],
        "final": [r["score"] for r in final["fits"]],
        "paired_quality_gains": paired,
        "quality_wins": sum(v > 0 for v in paired),
        "baseline_size": baseline["parameters"] + baseline["buffers"],
        "final_size": final["parameters"] + final["buffers"],
        "refit_cpu_seconds": sum(
            r["cpu_seconds"]
            for r in baseline["fits"] + (final["fits"] if selected != 1 else [])
        ),
        **compare(task, baseline, final),
    }
    if "plateau" in run:
        from .plateau import score_delta

        result["plateau"] = score_delta(run, result, test, seeds)
    else:
        result["assessment"] = scoring.assess(task, run, result)
    if task.suite in reference.SUITES:
        result["reference"] = reference.score(task, run, result, test, seeds)
    if task.suite == "diagnosis":
        result["diagnosis"] = research.diagnosis_result(task, run, result)
    if task.suite == "interactions":
        result["interactions"] = research.refit_arms(task, run, result, test, seeds)
    if profile:
        from statistics import mean

        from . import resources

        ref = result["assessment"]["reference_trial"]
        model = run["trials"][ref - 1]["candidate"]
        before = resources.profile(task, model)
        after = before if model == candidate else resources.profile(task, candidate)
        scores = result.get("plateau", {}).get("incumbent_scores", result["baseline"])
        result["resources"] = {
            "reference": before,
            "selected": after,
            "pareto": resources.pareto(
                task.metric, mean(scores), mean(result["final"]), before, after
            ),
        }
    return result
