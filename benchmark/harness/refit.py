"""Refit the locked menu selections on paired held-out data, outside the agent."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from . import data


def _save(path, obj):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(obj, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def _models(picks, tasks):
    """Only integer positions in the local, reviewed menus can select a model."""
    if not isinstance(picks, dict) or not picks:
        raise ValueError("Expected at least one task")
    models = {}
    arms = None
    for key, row in picks.items():
        if type(key) is not str or key not in tasks:
            raise ValueError(f"Unknown task {key!r}")
        if not isinstance(row, dict) or not row:
            raise ValueError(f"Missing policy selections for {key}")
        if any(type(a) is not str or not a.strip() for a in row):
            raise ValueError(f"Expected named policies for {key}")
        if arms is None:
            arms = set(row)
        if row.keys() != arms:
            raise ValueError(f"Different policies for {key}")
        task = tasks[key]
        menu = (task.base, *task.options)
        if any(type(i) is not int or not 0 <= i < len(menu) for i in row.values()):
            raise ValueError(f"Invalid menu index for {key}")
        # Include the incumbent even if every policy chose an edit. Identical
        # selections share one set of fits, independently on each pack.
        models[key] = {i: menu[i] for i in sorted({0, *row.values()})}
    return models


def _score(key, models, *, root, packs):
    import torch

    from benchmark.autoresearch import engine, incumbents, judge

    task = engine.TASKS[key]
    if task.suite == "discovery":
        # Edited sources come from Ada's checked-in templates. Verify the
        # archived incumbent against the benchmark's reviewed starting model.
        if models[0].candidate != incumbents.prefix(task)[1]["candidate"]:
            raise ValueError(f"Unexpected Discovery incumbent for {key}")
    elif any(set(model.candidate) != {"config"} for model in models.values()):
        raise ValueError(f"Expected only menu configurations for {key}")

    if task.policy.private:
        names = ("private", "replica") if task.suite == "discovery" else ("private",)
        draws = [judge.private_data(task, root / name) for name in names]
        if any(draw[2] != packs[name] for name, draw in zip(names, draws, strict=True)):
            raise ValueError(f"Changed held-out pack for {key}")
        if len(draws) == 2:
            a, b = draws
            if a[2] == b[2] or set(a[1]) & set(b[1]) or torch.equal(a[0][0], b[0][0]):
                raise ValueError(f"Expected independent Discovery samples for {key}")
    else:
        draws = [(engine.public_data(key, "test"), engine.REFITS, None)]

    results = []
    for test, seeds, _ in draws:
        if task.suite == "interactions":
            # private_data verified the complete factorial pack. The harness
            # protocol uses a fixed three paired fits for every menu.
            seeds = seeds[:3]
        if len(seeds) != 3 or len(set(seeds)) != 3:
            raise ValueError(f"Expected three paired seeds for {key}")
        scores = {}
        for index, option in models.items():
            fit = engine.evaluate(task, option.candidate, seeds, test)
            if fit["parameters"] + fit["buffers"] != option.size:
                raise ValueError(f"Refit changed architecture size on {key}")
            scores[str(index)] = [r["score"] for r in fit["fits"]]
        results.append(scores)
    _save(root / "scores" / f"{key}.json", results)
    return results


def refit(
    picks: dict[str, dict[str, int]], out: Path, workers: int = 1, *, tasks=None
) -> dict:
    """Return task -> packs -> string menu index -> three matched measurements.

    A pick of zero keeps the incumbent. Use a new private directory for every
    evaluation. Private datasets and refit seeds stay in that directory.
    """
    if type(workers) is not int or workers < 1:
        raise ValueError("Expected a positive worker count")
    out = Path(out).expanduser().resolve()
    if out.is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("Use a private output directory outside the checkout")
    current = data.load_tasks(current=True)
    models = _models(picks, current)
    if tasks is None:
        tasks = data.load_tasks()
    if any(tasks[key] != current[key] for key in models):
        raise ValueError(
            "Published menus differ from the current evaluator. Use benchmark.harness "
            "export and collect with --current, then optimize with the new --cache."
        )

    from benchmark.autoresearch import engine, judge

    out.mkdir(parents=True, mode=0o700, exist_ok=False)
    (out / "scores").mkdir()
    _save(out / "lock.json", {"picks": picks, "digest": data.digest(picks)})
    private = [engine.TASKS[k] for k in models if engine.TASKS[k].policy.private]
    discovery = [t for t in private if t.suite == "discovery"]
    packs = {}
    if private:
        packs["private"] = judge.provision(out / "private", private)
    if discovery:
        packs["replica"] = judge.provision(out / "replica", discovery)
    _save(out / "packs.json", packs)

    worker = partial(_score, root=out, packs=packs)
    result = {}
    with ProcessPoolExecutor(max_workers=min(workers, len(models))) as pool:
        rows = pool.map(worker, models, models.values())
        for key, scores in zip(models, rows, strict=True):
            result[key] = scores
            if len(result) % 20 == 0 or len(result) == len(models):
                print(f"Refitted {len(result)}/{len(models)} tasks", flush=True)
    return result
