"""Run trusted policies on identical workloads. Only export numerical evidence and receipts."""

import hashlib
import json
import platform
import subprocess
from functools import partial
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

from examples.researchers import runner, scorecard

from . import catalog, challenge, engine, plateau, research, study
from . import results_card as cards

ROOT = Path(__file__).resolve().parents[2]


def revision():
    if (ROOT / "REVISION").is_file():
        return (ROOT / "REVISION").read_text().strip()
    if not (ROOT / ".git").exists():
        return "unversioned"

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    return git("rev-parse", "HEAD") + ("-dirty" if git("status", "--porcelain") else "")


def plan(keys, index, agent_hash=None):
    return {
        "revision": revision(),
        "environment": {
            "python": platform.python_version(),
            **{
                name: version(name)
                for name in ("torch", "numpy", "scipy", "scikit-learn")
            },
        },
        "catalog": catalog.digest(index),
        "agents": ["Ada", "Candidate"] if agent_hash else list(scorecard.ARMS),
        "candidate_sha256": agent_hash,
        "tasks": keys,
    }


def _reviewed_agent(path, expected):
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != expected:
        raise ValueError("Agent changed after the plan was written")
    namespace = {"__name__": "instinct_researcher", "__file__": str(path)}
    # The local adapter is a trusted Python extension. Execute the exact bytes
    # identified by the run plan, never code embedded in a results file.
    exec(compile(source, str(path), "exec"), namespace)  # noqa: S102
    if not callable(namespace.get("propose")):
        raise TypeError("A researcher must implement propose(packet, task, history)")
    return SimpleNamespace(
        propose=namespace["propose"], predict=namespace.get("predict")
    )


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _design(task, trial):
    # Publish only registered settings. For code, keep the digest used for ties.
    candidate = trial["candidate"]
    if task.suite == "discovery":
        return study.digest(candidate)
    return candidate["config"]


def _measurements(task, run, result, receipt, packs):
    """Check operator files before projecting them to a shareable result."""
    if (
        study.check_lock(run) != task
        or run["commitment"] != receipt
        or result["commitment"] != receipt
        or result["task"] != task.id
        or run["lock"]["selected"] != result["selected"]
        or run["lock"]["validation_best"] != result["selected"]
    ):
        raise ValueError(f"Lock or selection mismatch for {task.id}")
    selected = result["selected"]
    rows = run["trials"]
    assessment = result["assessment"]
    ref = assessment["reference_trial"]
    success = assessment["confirmed"]
    detail = {}
    if task.suite == "plateau":
        if ref != plateau.check_prefix(run)["lock"]["selected"]:
            raise ValueError("Plateau reference changed")
    elif task.suite == "diagnosis":
        success = result["diagnosis"]["solved"]
        detail = {
            "prediction": run["prediction"]["choice"],
            "adapter": rows[selected - 1]["candidate"]["config"]["adapter"],
        }
    elif task.suite == "interactions":
        success = result["interactions"]["correct"]
        detail = {
            "prediction": run["prediction"]["choice"],
            "arm": next(
                k for k, r in research.arms(task, run).items() if r["trial"] == selected
            ),
        }
    if task.suite == "discovery":
        records = result["packs"]
        if challenge.assess(run, records) != assessment:
            raise ValueError("Discovery score differs from its measurements")
    else:
        records = [result]
        if task.suite == "interactions":
            records.append(result["replication"])
    workloads = []
    for record, expected in zip(records, packs, strict=True):
        if (
            record["task"] != task.id
            or record["commitment"] != receipt
            or record["pack"] != expected
            or record["selected"] != selected
            or record["metric"] != task.metric
        ):
            raise ValueError(f"Refit does not match locked task or pack for {task.id}")
        if task.suite == "interactions":
            scores = record["interactions"]["scores"]
            if (
                scores["base"] != record["baseline"]
                or scores[detail["arm"]] != record["final"]
            ):
                raise ValueError("Interaction refits disagree with the selected arm")
            workloads.append({arm: scores[arm] for arm in research.ARMS})
        elif task.suite == "discovery":
            workloads.append(
                {"reference": record["incumbent"], "selected": record["final"]}
            )
        else:
            values = {"starter": record["baseline"], "selected": record["final"]}
            if task.suite == "plateau":
                values["reference"] = record["plateau"]["incumbent_scores"]
            workloads.append(values)

    validation = []
    for trial in rows:
        if "error" in trial:
            validation.append(None)
        else:
            fit = trial["validation"]
            validation.append(
                {
                    "design": _design(task, trial),
                    "scores": [v["score"] for v in fit["fits"]],
                    "elements": fit["parameters"] + fit["buffers"],
                }
            )
    return {
        "lock": receipt,
        "selected": selected,
        "reference": ref,
        "invalid": run["lock"]["invalid"],
        "validation": validation,
        "workloads": workloads,
        "confirmed": assessment["confirmed"],
        "supported": assessment["supported"],
        "success": success,
        "points": assessment.get("points"),
        **detail,
    }


def collect(root, design):
    receipts = _load(root / "receipts.json")
    packs = _load(root / "packs.json")
    if set(design["tasks"]) != receipts.keys():
        raise ValueError("Different task coverage in the plan and locks")
    rows = {}
    for key in design["tasks"]:
        task = engine.TASKS[key]
        if set(design["agents"]) != receipts[key].keys():
            raise ValueError(f"Incomplete paired locks for {key}")
        expected = [packs["private"]] if task.policy.private else [None]
        if task.suite in ("discovery", "interactions"):
            expected.append(packs["replica"])
        rows[key] = {
            arm: _measurements(
                task,
                _load(root / key / f"{arm}.json"),
                _load(root / key / f"{arm}.score.json"),
                receipts[key][arm],
                expected,
            )
            for arm in design["agents"]
        }
    body = {"format": cards.FORMAT, "plan": design, "packs": packs, "results": rows}
    card = {**body, "sha256": catalog.digest(body)}
    cards.check(card, verify=True)
    return card


def execute(keys, out, workers, *, agent=None, reviewed=False):
    if agent and not reviewed:
        raise ValueError(
            "Review the local policy and its generated code before using --allow-reviewed-code"
        )
    index = catalog.read(verify=True)
    out = out.expanduser().resolve()
    sha = None
    factory = None
    if agent:
        path = agent.expanduser().resolve(strict=True)
        if not path.is_file() or path.suffix != ".py":
            raise ValueError("Choose a reviewed Python file ending in .py")
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        factory = partial(_reviewed_agent, path, sha)
    design = plan(keys, index, sha)
    runner.benchmark(keys, out, workers, agent=factory, plan=design)
    if _load(out / "plan.json") != design:
        raise ValueError("The evaluation plan changed")
    card = collect(out, design)
    runner.save(out / "result.json", card)
    return card


def verify_measurement(key, row):
    """Rescore the numerical export. No participant code is read or executed."""
    import math

    from . import scoring

    task = engine.TASKS[key]
    v = row["validation"]
    packs = row["workloads"]
    selected, ref = row["selected"], row["reference"]
    if task.suite == "plateau":
        original = plateau.record(task)
        if ref != original["lock"]["selected"]:
            raise ValueError(f"Wrong Plateau incumbent for {key}")
        fixed = original["trials"]
    elif task.suite == "discovery":
        fixed = challenge.start(task)["trials"]
    else:
        fixed = []
    for stored, trial in zip(v[: len(fixed)], fixed, strict=True):
        raw = trial["validation"]
        if (
            stored["design"] != _design(task, trial)
            or stored["scores"] != [f["score"] for f in raw["fits"]]
            or stored["elements"] != raw["parameters"] + raw["buffers"]
        ):
            raise ValueError(f"Changed supplied history for {key}")
    measured = [
        scoring.measurement(t["scores"], t["elements"]) if t else None for t in v
    ]
    candidates = []
    for i, (trial, fit) in enumerate(zip(v, measured, strict=True), 1):
        if not trial:
            continue
        design = trial["design"]
        comparison = engine.compare(task, measured[0], fit)
        if task.suite == "plateau" and i > len(fixed):
            comparison["eligible"] &= scoring.gate(task, measured[ref - 1], fit)
        candidates.append(
            {
                **comparison,
                "candidate": {"config": design},
                "trial": i,
                "validation": fit,
            }
        )

    if task.suite == "discovery":
        # Same ordering as study.best_trial, using the saved digest of each
        # implementation instead of importing or executing submitted source.
        best = max(
            candidates,
            key=lambda t: (
                t["gain"],
                -t["validation"]["parameters"],
                v[t["trial"] - 1]["design"],
            ),
        )
    else:
        menu = {study.digest({"config": config}) for config in task.grid()}
        if v[0]["design"] != task.baseline or any(
            study.digest(t["candidate"]) not in menu for t in candidates
        ):
            raise ValueError(f"Unknown setting or incorrect starter for {key}")
        best = study.best_trial(task, candidates)
        if task.suite == "interactions":
            arms = research.arms(task, {"trials": candidates})
            if arms[row["arm"]]["trial"] != selected:
                raise ValueError(
                    f"Selected arm differs from the validation trial for {key}"
                )
    if best["trial"] != selected:
        raise ValueError(f"Selection differs from the validation leader for {key}")
    if task.suite == "discovery":
        # challenge.assess also checks the private session, which cannot be shared.
        val = challenge.compare_scores(
            task.metric, v[1]["scores"], v[selected - 1]["scores"]
        )
        tests = [
            challenge.compare_scores(task.metric, p["reference"], p["selected"])
            for p in packs
        ]
        severe = any(t["severe"] for t in tests)
        confirmed = (
            not severe
            and val["delta"] >= val["minimum"] - 1e-12
            and all(
                t["delta"] >= t["minimum"] - 1e-12
                and t["wins"] > len(engine.REFITS) / 2
                for t in tests
            )
        )
        supported = confirmed and all(
            t["interval"][0] >= t["minimum"] - 1e-12 for t in tests
        )
        points = -100 if severe else 100 * min(t["headroom_fraction"] for t in tests)
        if not math.isclose(row["points"], points, abs_tol=1e-10):
            raise ValueError(f"Discovery points differ on {key}")
        success = confirmed
    else:
        # scoring.assess consumes just the starter, the incumbent and the selected trial.
        run = {
            "trials": [{"validation": t} if t else {} for t in measured],
            "lock": {"selected": selected},
        }
        pack = packs[0]
        factorial = task.suite == "interactions"
        scores = {
            "baseline": pack["base" if factorial else "starter"],
            "baseline_size": v[0]["elements"],
            "final": pack[row["arm"] if factorial else "selected"],
            "final_size": v[selected - 1]["elements"],
        }
        result = scoring.assess(
            task, run, scores, ref, pack.get("reference"), v[ref - 1]["elements"]
        )
        confirmed, supported = result["confirmed"], result["supported"]
        success = confirmed
        if factorial:
            tests = [research.contrast(task, p) for p in packs]
            success = research.interaction_verdict(row["prediction"], *tests)["correct"]
        elif task.suite == "diagnosis":
            owner = engine.OWNERS[key]
            if (
                row["prediction"] not in owner.options(task)
                or row["adapter"] not in task.choices["adapter"]
            ):
                raise ValueError(f"Unknown cause or repair for {key}")
            success = (
                row["prediction"] == owner.answer(task)
                and {"adapter": row["adapter"]} == owner.repair(task)
                and confirmed
            )
    if (confirmed, supported, success) != (
        row["confirmed"],
        row["supported"],
        row["success"],
    ):
        raise ValueError(f"Outcomes differ from paired measurements for {key}")
