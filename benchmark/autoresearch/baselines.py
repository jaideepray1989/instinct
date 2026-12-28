"""Compare matched architecture policies on a fixed task list and evaluation round."""

import argparse
import json
import random
from itertools import combinations
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.special import ndtr
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF

from . import engine, judge, plateau, study
from .spec import canonical_name

SUITES = ("search", "transfer", "plateau")
POLICIES = {
    "no-change": "Retain the supplied validation leader.",
    "random": "Test an unused setting sampled uniformly without replacement.",
    "greedy": "Change as few axes as possible around the validation leader.",
    "evolution": "Recombine promising parents and mutate one architecture axis.",
    "bayes": "Test a setting with high expected improvement under a categorical GP.",
}


def bayesian(task, history, unused, rng):
    """Expected improvement for one-hot categories with a fixed isotropic kernel."""
    axes = [(k, option) for k, options in task.choices.items() for option in options]

    def encode(configs):
        return np.array(
            [[c[k] == option for k, option in axes] for c in configs], dtype=float
        )

    gains = [row["gain"] for row in history if row.get("eligible")]
    # Failed fits or quality gates must never look as good as the starter.
    penalty = min(gains) - max(max(gains) - min(gains), 1e-6)
    values = [r["gain"] if r.get("eligible") else penalty for r in history]
    x = encode(r["candidate"]["config"] for r in history)
    gp = GaussianProcessRegressor(
        kernel=RBF(1.0), optimizer=None, alpha=1e-6, normalize_y=True
    )
    gp.fit(x, values)
    mu, sigma = gp.predict(encode(unused), return_std=True)
    improvement = mu - max(gains)
    z = improvement / np.maximum(sigma, 1e-12)
    expected = improvement * ndtr(z) + sigma * np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
    return unused[
        rng.choice(
            np.flatnonzero(np.isclose(expected, expected.max(), atol=1e-14, rtol=1e-10))
        )
    ]


def propose(task, policy, history, unused, rng):
    if policy == "random" or (policy in ("evolution", "bayes") and len(history) < 3):
        return rng.choice(unused)
    if policy == "bayes":
        return bayesian(task, history, unused, rng)
    if policy == "greedy":
        target = study.best_trial(task, history)["candidate"]["config"]
    elif policy == "evolution":
        eligible = [r for r in history if r.get("eligible")]
        elites = sorted(eligible, key=lambda r: r["gain"], reverse=True)[:3]
        parents = [
            r["candidate"]["config"] for r in rng.sample(elites, min(2, len(elites)))
        ]
        target = {key: rng.choice(parents)[key] for key in task.choices}
        axis = rng.choice([k for k, v in task.choices.items() if len(v) > 1])
        target[axis] = rng.choice([v for v in task.choices[axis] if v != target[axis]])
    else:
        raise ValueError(f"Unknown search policy {policy}")
    # Nearest unused neighbour, breaking all ties using the policy's private RNG.
    return min(
        unused, key=lambda c: (sum(c[k] != target[k] for k in target), rng.random())
    )


def search(task, policy, seed, resume=False):
    if task.suite not in SUITES or policy not in POLICIES:
        raise ValueError("Unsupported task or baseline policy")
    run = plateau.resume(task) if resume else study.new_session(task)
    history = run["trials"]
    used = [row["candidate"]["config"] for row in history]
    unused = [cfg for cfg in task.grid() if cfg not in used]
    rng = random.Random(engine.public_seed(task, f"comparison/{seed}"))
    while policy != "no-change" and len(history) < engine.BUDGET and unused:
        cfg = propose(task, policy, history, unused, rng)
        unused.remove(cfg)
        warmup = policy in ("bayes", "evolution") and len(history) < 3
        study.attempt(run, {"config": cfg}, POLICIES["random" if warmup else policy])
    study.lock(run)
    study.check_lock(run)
    return run


def paired_bootstrap(diff):
    """95% percentile interval for a mean difference, resampling whole tasks."""
    if len(diff) < 2:
        return None
    draws = np.random.default_rng(1517).integers(len(diff), size=(10000, len(diff)))
    return np.quantile(diff[draws].mean(axis=1), [0.025, 0.975]).tolist()


def summarize(rows, policies, tasks, seeds):
    """Aggregate outcomes with paired task resampling and equal task weights."""
    outcomes = {(r["policy"], r["task"], r["seed"]): r["score"] for r in rows}
    if len(outcomes) != len(rows) or len(rows) != len(tasks) * len(policies) * len(
        seeds
    ):
        raise ValueError("Incomplete or duplicate policy trial")
    # A reference without a practical gain has no share on any session of its task.
    scored = [
        key
        for key in tasks
        if all(
            outcomes[name, key, seed].get("reference", {}).get("share") is not None
            for name in policies
            for seed in seeds
        )
    ]
    rates, shares, totals, pairs = {}, {}, {}, []
    for name in policies:
        cells = [
            [outcomes[name, k, seed]["assessment"] for seed in seeds] for k in tasks
        ]
        rivals = [
            [outcomes[name, k, seed]["reference"] for seed in seeds] for k in scored
        ]
        confirmed = np.array(
            [[a["confirmed"] for a in task] for task in cells], dtype=float
        )
        rates[name] = confirmed.mean(axis=1)
        shares[name] = np.array([mean(r["share"] for r in task) for task in rivals])
        totals[name] = {
            "confirmed": int(confirmed.sum()),
            "rate": float(confirmed.mean()),
            "no_credit": sum(a["delta"] is None for task in cells for a in task),
            "by_task": {},
        }
        if scored:
            totals[name]["reference"] = {
                "tasks": len(scored),
                "mean_share": float(shares[name].mean()),
                "matched": sum(r["matched"] for task in rivals for r in task),
                "beaten": sum(r["beaten"] for task in rivals for r in task),
                "share_by_task": dict(zip(scored, shares[name].tolist(), strict=True)),
            }
        for key, rate, values in zip(tasks, rates[name], cells, strict=True):
            deltas = [a["delta"] for a in values if a["delta"] is not None]
            task = engine.TASKS[key]
            totals[name]["by_task"][key] = {
                "unit": task.metric if task.track == "quality" else "size_fraction",
                "confirmed_rate": float(rate),
                "eligible_runs": len(deltas),
                "mean_eligible_delta": mean(deltas) if deltas else None,
            }
    for left, right in combinations(policies, 2):
        diff = rates[left] - rates[right]
        pair = {
            "left": left,
            "right": right,
            "rate_difference": float(diff.mean()),
            "task_bootstrap_95": paired_bootstrap(diff),
        }
        if scored:
            gap = shares[left] - shares[right]
            pair["share_difference"] = float(gap.mean())
            pair["share_bootstrap_95"] = paired_bootstrap(gap)
        pairs.append(pair)
    return {"policies": totals, "pairs": pairs}


def benchmark(out, tasks, policies, seeds, resume=False, pack=None):
    if not all(
        items and len(items) == len(set(items)) for items in (tasks, policies, seeds)
    ):
        raise ValueError("Provide distinct tasks, policies and search seeds")
    if any(k not in engine.TASKS or engine.TASKS[k].suite not in SUITES for k in tasks):
        raise ValueError("Select Architecture Search, Transfer or Plateau tasks")
    if any(name not in POLICIES for name in policies):
        raise ValueError("Unknown baseline policy")
    if resume and any(not engine.TASKS[k].policy.plateau for k in tasks):
        raise ValueError("A continuation requires Plateau tasks")
    if any(engine.TASKS[k].policy.private for k in tasks) and pack is None:
        raise ValueError("A private test pack is required")
    out.mkdir(parents=True, exist_ok=False)
    plan = {"tasks": tasks, "seeds": seeds, "plateau": resume, "policies": policies}
    (out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    frozen = []
    with (out / "search.jsonl").open("x", encoding="utf-8") as file:
        for key in tasks:
            for seed in seeds:
                for policy in policies:
                    run = search(engine.TASKS[key], policy, seed, resume)
                    row = {"task": key, "seed": seed, "policy": policy, "run": run}
                    file.write(json.dumps(row, allow_nan=False) + "\n")
                    frozen.append(row)
    receipt = study.digest(frozen)
    print(f"Frozen {len(frozen)} sessions {receipt}", flush=True)
    rows = []
    with (out / "refits.jsonl").open("x", encoding="utf-8") as file:
        for session in frozen:
            run = session["run"]
            score = judge.score(run, pack)
            if (
                score["task"] != session["task"]
                or score["commitment"] != run["commitment"]
            ):
                raise ValueError("Score differs from the frozen session")
            row = {k: session[k] for k in ("task", "seed", "policy")}
            row["score"] = score
            file.write(json.dumps(row, allow_nan=False) + "\n")
            rows.append(row)
    if len({r["score"]["pack"] for r in rows if r["score"]["pack"] is not None}) > 1:
        raise ValueError("Test pack changed during evaluation")
    report = {**plan, "receipt": receipt, **summarize(rows, policies, tasks, seeds)}
    (out / "summary.json").write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--task",
        action="append",
        type=canonical_name,
        help="Repeat to match several tasks",
    )
    group.add_argument("--suite", type=canonical_name, choices=SUITES)
    parser.add_argument(
        "--plateau",
        action="store_true",
        help="Start all policies from the same four supplied trials",
    )
    parser.add_argument("--pack", type=Path, help="Required for private suites")
    parser.add_argument(
        "--policy",
        action="append",
        choices=POLICIES,
        help="Repeat to select a subset. Defaults to all five.",
    )
    parser.add_argument("--seed", type=int, default=42, help="First policy seed")
    parser.add_argument(
        "--repeats", type=int, default=3, help="Consecutive policy seeds"
    )
    parser.add_argument("--out", type=Path, required=True, help="New results directory")
    args = parser.parse_args()
    tasks = args.task or [
        k for k in engine.task_ids() if engine.TASKS[k].suite == args.suite
    ]
    seeds = list(range(args.seed, args.seed + args.repeats))
    try:
        report = benchmark(
            args.out,
            tasks,
            args.policy or list(POLICIES),
            seeds,
            args.plateau,
            args.pack,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    for name, stats in report["policies"].items():
        line = f"{name:12} {stats['confirmed']}/{len(tasks) * len(seeds)} confirmed"
        if rival := stats.get("reference"):
            line += (
                f"  {rival['mean_share']:.0%} of the reference gain"
                f"  {rival['matched']}/{rival['tasks'] * len(seeds)} matched"
            )
        print(line)


if __name__ == "__main__":
    main()
