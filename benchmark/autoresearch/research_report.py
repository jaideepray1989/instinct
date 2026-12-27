"""Audit and publish the operator reference experiments without private inputs."""

import json
import math
from pathlib import Path
from statistics import mean

from . import engine, research, scoring, study
from .report import FAMILIES, METRICS, ROOT, require
from .spec import SUITES
from .validate_research import tasks


def verify(task, run, result):
    """Recompute derived numbers, including uncertainty, from matched per-seed scores."""
    key = task.id
    owner = engine.OWNERS[key]

    def check(condition):
        require(condition, key)

    check(study.check_lock(run) == task)
    check(
        run["scoring"] == scoring.RULE_ID and result["commitment"] == run["commitment"]
    )
    check(
        result["task"] == key
        and result["metric"] == task.metric
        and result["track"] == task.track
    )
    check(len(result["pack"]) == 64 and result["examples"] > 0)
    history = run["trials"]
    factorial = task.suite == "interactions"
    check(len(history) == (4 if factorial else 2) and not run["lock"]["invalid"])
    for i, row in enumerate(history, 1):
        v = row["validation"]
        check(
            i == row["trial"]
            and [f["seed"] for f in v["fits"]] == list(engine.VALIDATION)
        )
        check(v["score"] == mean(f["score"] for f in v["fits"]))
        check(
            0
            < v["parameters"]
            <= v["parameters"] + v["buffers"]
            <= engine.MAX_PARAMETERS
        )
        for f in v["fits"]:
            check(f["parameters"] == v["parameters"] and f["buffers"] == v["buffers"])
            check(
                all(
                    math.isfinite(x) for x in [*f["loss"], f["score"], f["cpu_seconds"]]
                )
            )
            check(len(f["loss"]) == 3 and 0 < f["cpu_seconds"] <= engine.MAX_SECONDS)
        check(
            all(
                row[k] == value
                for k, value in engine.compare(
                    task, history[0]["validation"], v
                ).items()
            )
        )
    selected = run["lock"]["selected"]
    check(
        selected
        == result["selected"]
        == (run["lock"]["validation_best"] if factorial else 2)
    )
    for field, trial in (("baseline", 1), ("final", selected)):
        v = history[trial - 1]["validation"]
        check(result[field + "_size"] == v["parameters"] + v["buffers"])
        check(
            len(result[field]) == len(engine.REFITS)
            and all(math.isfinite(x) for x in result[field])
        )
    expected = engine.compare(
        task,
        *(
            scoring.measurement(result[k], result[k + "_size"])
            for k in ("baseline", "final")
        ),
    )
    check(all(result[k] == v for k, v in expected.items()))
    direction = -1 if task.metric in ("rmse", "nll") else 1
    gains = [
        direction * (a - b)
        for a, b in zip(result["final"], result["baseline"], strict=True)
    ]
    check(
        result["paired_quality_gains"] == gains
        and result["quality_wins"] == sum(x > 0 for x in gains)
    )
    check(result["assessment"] == scoring.assess(task, run, result))
    if task.suite == "diagnosis":
        check(history[1]["candidate"] == {"config": owner.repair(task)})
        check(
            result["diagnosis"] == research.diagnosis_result(task, run, result)
            and result["diagnosis"]["correct"]
        )
        evidence = owner.witness(task)
        check(
            evidence["pairs"] > 0
            and set(evidence["collisions"]) == set(task.choices["adapter"])
        )
        for mode, count in evidence["collisions"].items():
            check(
                count
                == (0 if mode == owner.repair(task)["adapter"] else evidence["pairs"])
            )
    elif task.suite == "discovery":
        check(history[1]["candidate"] == {"source": owner.reference(task)})
        check(owner.starter(task) != owner.reference(task) and not task.choices)
    else:
        scores = result["interactions"]["scores"]
        check(
            set(scores) == set(research.ARMS)
            and run["prediction"]["choice"] == "additive"
        )
        for name, row in research.arms(task, run).items():
            check(
                len(scores[name]) == len(engine.REFITS)
                and all(math.isfinite(x) for x in scores[name])
            )
            if row["trial"] == selected:
                check(scores[name] == result["final"])
        check(scores["base"] == result["baseline"])
        check(result["interactions"] == research.interaction_result(task, run, scores))


def audit_ablations(task, run, record):
    """The known repair must beat every registered alternative on development data."""
    t = task.id
    require(record["task"] == t and record["commitment"] == run["commitment"], t)
    models = record["validation"]
    require(set(models) == set(task.choices["adapter"]), t)
    for row in run["trials"]:
        require(row["validation"] == models[row["candidate"]["config"]["adapter"]], t)
    base, repair = run["trials"]
    fixed = repair["candidate"]["config"]["adapter"]
    for mode, val in models.items():
        fits = val["fits"]
        require([f["seed"] for f in fits] == list(engine.VALIDATION), t)
        require(
            all(
                math.isfinite(x)
                for f in fits
                for x in [*f["loss"], f["score"], f["cpu_seconds"]]
            ),
            t,
        )
        require(val["score"] == mean(f["score"] for f in fits), t)
        require(
            all(
                val[k] == base["validation"][k] == f[k]
                for k in ("parameters", "buffers")
                for f in fits
            ),
            t,
        )
        if mode != fixed:
            require(engine.compare(task, val, models[fixed])["quality_gain"] > 0, t)


def verify_receipts(rows, receipts):
    """Check the original lock digest and each independently replaced workload."""
    replacements = receipts.get("replacements", {})
    require(replacements.keys() <= {t.id for t, *_ in rows}, "unknown replacement")
    original, current = [], []
    pack_ids = set()
    for source in (receipts, *replacements.values()):
        for field in ("first_pack", "second_pack"):
            require(source[field] not in pack_ids, "repeated research pack")
            pack_ids.add(source[field])
    for task, run, first, second in rows:
        source = replacements.get(task.id, receipts)
        require(
            first["pack"] == source["first_pack"]
            and second["pack"] == source["second_pack"],
            f"research packs for {task.id}",
        )
        lock = run["commitment"]
        current.append(lock)
        if task.id in replacements:
            require(source["prior_lock"] != lock, f"unchanged lock for {task.id}")
            original.append(source["prior_lock"])
        else:
            original.append(lock)
    require(receipts["locks"] == study.digest(original), "original research locks")
    if replacements:
        require(
            receipts["current_locks"] == study.digest(current), "current research locks"
        )


def verified():
    def load(name):
        path = ROOT / "results" / f"research-{name}.jsonl"
        return list(map(json.loads, path.read_text().splitlines()))

    rows = list(
        zip(tasks(), load("search"), load("refits"), load("replication"), strict=True)
    )
    require(len(rows) == 140, "research tasks")
    receipts = json.loads((ROOT / "results" / "research-receipts.json").read_text())
    verify_receipts(rows, receipts)
    records = (ROOT / "results" / "diagnosis-ablations.jsonl").read_text().splitlines()
    require(len(records) == 50, "diagnosis ablations")
    for i, (task, run, result, replication) in enumerate(rows, 1):
        verify(task, run, result)
        verify(task, run, replication)
        ablations = None
        if task.suite == "diagnosis":
            record = json.loads(records[i - 1])
            audit_ablations(task, run, record)
            ablations = record["validation"]
        yield i, task, run, result, replication, ablations


def title(task):
    if task.suite == "diagnosis":
        return engine.OWNERS[task.id].scenario(task)
    return task.title


def verdict(r):
    a = r["assessment"]
    if a["supported"]:
        return "Confirmed with interval support"
    if a["confirmed"]:
        return "Confirmed"
    if r["selected"] == 1:
        return "Starter retained"
    if a["delta"] < 0:
        return "Regressed"
    return "Below confirmation criteria"


def measurements(values):
    return " · ".join(f"{v:.6g}" for v in values)


def card(i, t, run, r, replication, ablations):
    owner = engine.OWNERS[t.id]
    a = r["assessment"]
    metric = METRICS[t.metric]
    factorial = t.suite == "interactions"
    lines = [
        f"# {title(t)}",
        "",
        f"[AutoResearch](../../../README.md) › [{t.policy.title}](../../README.md) › {FAMILIES[t.family]} · `{t.id}`",
        "",
        "**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.",
        "",
        "## Research question",
        "",
        t.problem,
        "",
        f"**Data** · {t.source}",
        "",
        f"**Evaluation** · {t.shift}",
        "",
        (
            f"**Objective** · {metric}. Each architecture trains for {t.steps} AdamW steps at learning rate {t.lr:g}, "
            f"with batches of {engine.BATCH}. Keep the model family and prediction interface fixed. "
            f"Each fit uses one CPU thread, at most {engine.MAX_SECONDS} CPU seconds and {engine.MAX_PARAMETERS:,} parameter and buffer elements. "
            f"The session allows up to {engine.BUDGET} trials including the starter."
        ),
        "",
        "## Architectural intervention",
        "",
        owner.rationale(t),
        "",
    ]
    if t.suite == "diagnosis":
        proof = owner.witness(t)
        cause = owner.answer(t)
        lines.extend(
            [
                (
                    f"The operator supplied the known diagnosis **{cause}** and locked the `{owner.repair(t)['adapter']}` repair. "
                    "The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits."
                ),
                "",
                (
                    f"An independent development probe compares {proof['pairs']} pairs with different labels. "
                    "The starter and every alternative except the designated repair map every pair to identical encoder features. "
                    "The repair separates all pairs before the learned head."
                ),
                "",
                "| Candidate cause | Explanation |",
                "|---|---|",
            ]
        )
        lines.extend(f"| {k} | {v} |" for k, v in owner.options(t).items())
        lines.extend(
            ["", "Starter training loss at the first, middle and last updates", ""]
        )
        lines.extend(
            f"- Seed {f['seed']} · {measurements(f['loss'])}"
            for f in run["trials"][0]["validation"]["fits"]
        )
        lines.extend(
            [
                "",
                f"Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L{i}) of every registered adapter with the same training budget",
                "",
                f"| Adapter | Mean {metric} | Colliding pairs |",
                "|---|---:|---:|",
            ]
        )
        for mode in t.choices["adapter"]:
            lines.append(
                f"| `{mode}` | {ablations[mode]['score']:.6g} | {proof['collisions'][mode]}/{proof['pairs']} |"
            )
        lines.append("")
    elif t.suite == "discovery":
        lines.extend(
            [
                "The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.",
                "",
                "<details><summary>Reference PyTorch model</summary>",
                "",
                "```python",
                owner.reference(t).strip(),
                "```",
                "",
                "</details>",
                "",
            ]
        )
    else:
        k1, k2 = t.choices
        lines.extend(
            [
                (
                    f"Factor A switches on `{k1}`. Factor B switches on `{k2}`. The four models use matched data, optimization steps and seeds. "
                    "The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm."
                ),
                "",
            ]
        )
    lines.extend(
        [
            "## Measurements",
            "",
            (
                f"Scores use **{metric}**. Each of the three refits uses the same {r['examples']:,} held-out examples. "
                "The check mark identifies the locked model."
            ),
            "",
            "| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    if factorial:
        rows = research.arms(t, run)
        scores = r["interactions"]["scores"]
    else:
        rows = dict(
            zip(
                ("Starter", "Repair" if t.suite == "diagnosis" else "Reference"),
                run["trials"],
                strict=True,
            )
        )
        scores = dict(zip(rows, (r["baseline"], r["final"]), strict=True))
    for name, row in rows.items():
        v = row["validation"]
        val = measurements([f["score"] for f in v["fits"]])
        label = f"**{name}** ✓" if row["trial"] == r["selected"] else name
        lines.append(
            f"| {label} | {v['parameters'] + v['buffers']:,} | {val} | {v['score']:.6g} | {measurements(scores[name])} | {mean(scores[name]):.6g} |"
        )
    lo, hi = a["paired_quality_interval"]
    lines.extend(
        [
            "",
            (
                f"**{verdict(r)}** · The locked model's signed gain over the starter was {a['validation_delta']:+.6g} on validation "
                f"and {a['delta']:+.6g} on test. It won {a['quality_wins']} of 3 pairs. "
                f"The 95% paired interval is [{lo:+.6g}, {hi:+.6g}]. The required gains were {a['validation_minimum']:.6g} and {a['test_minimum']:.6g}, respectively."
            ),
            "",
        ]
    )
    if factorial:
        info = r["interactions"]
        lines.extend(
            [
                "## Interaction effect",
                "",
                (
                    "The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. "
                    "The last column compares the joint mean with the stronger single intervention on that split."
                ),
                "",
                "| Split | Contrast | 95% paired interval | Effect | Interval supports effect | Joint over best single |",
                "|---|---:|---:|---|---|---:|",
            ]
        )
        for split in ("validation", "test"):
            effect = info[split]
            lo, hi = effect["interval"]
            lines.append(
                f"| {split.title()} | {effect['contrast']:+.6g} | [{lo:+.6g}, {hi:+.6g}] | {effect['effect']} | {'Yes' if effect['supported'] else 'No'} | {effect['joint_over_best_single']:+.6g} |"
            )
        lines.extend(
            [
                "",
                (
                    f"The additive forecast {'matched' if info['correct'] else 'missed'} the measured test category. "
                    "An interval that crosses a category boundary leaves the effect unresolved."
                ),
                "",
            ]
        )
    second = replication["assessment"]
    lo, hi = second["paired_quality_interval"]
    lines.extend(
        [
            "## Replication",
            "",
            (
                f"The evaluator used the same locked selection on a second pack with fresh seeds and {replication['examples']:,} examples. "
                f"The starter averaged {mean(replication['baseline']):.6g} and the selection averaged {mean(replication['final']):.6g}. "
                f"Signed gain was {second['delta']:+.6g} with a 95% paired interval of [{lo:+.6g}, {hi:+.6g}]. **{verdict(replication)}**."
            ),
            "",
        ]
    )
    if factorial:
        other = replication["interactions"]["test"]
        lines.extend(
            [
                (
                    f"The replication contrast was {other['contrast']:+.6g} ({other['effect']}). "
                    f"The interval {'supports' if other['supported'] else 'does not resolve'} this category."
                ),
                "",
            ]
        )
    lines.extend(
        [
            (
                "The intervals describe seed variation on one workload. Positive gains always favor the change. "
                "Use fresh workloads and independent sessions for researcher comparisons."
            ),
            "",
            f"`python -m benchmark.autoresearch export {t.id} .grove/{t.slug}-packet`",
            "",
            (
                f"[Task and model code](../../../{Path(owner.__file__).name}) · [Locked validation trials](../../../results/research-search.jsonl#L{i}) · "
                f"[Held-out scores](../../../results/research-refits.jsonl#L{i}) · [Replication](../../../results/research-replication.jsonl#L{i}) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)"
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def render_research():
    records = list(verified())
    files = {}
    intro = {
        "diagnosis": "Identify the branch that loses information before testing a repair. The operator used the known cause to check the repair. These controlled probes share seven starter families.",
        "discovery": "Design a trainable architecture without preset options. Each case shows a reviewed example, including failures to transfer.",
        "interactions": "Predict how two changes combine and measure all four combinations. The effect column describes the held-out contrast. A separate outcome compares the validation selection against its starter.",
    }
    for suite in research.SUITES:
        rows = [row for row in records if row[1].suite == suite]
        n = sum(r["assessment"]["confirmed"] for _, _, _, r, _, _ in rows)
        strong = sum(r["assessment"]["supported"] for _, _, _, r, _, _ in rows)
        both = sum(
            r["assessment"]["confirmed"] and other["assessment"]["confirmed"]
            for _, _, _, r, other, _ in rows
        )
        lines = [
            f"# {SUITES[suite].title} · AutoResearch",
            "",
            f"[All experiments](../README.md) · [Run this suite](../RESEARCH.md#{suite}) · [Scoring](../SCORING.md) · {len(rows)} quality tasks",
            "",
            intro[suite],
            "",
            (
                f"On the first reference pack, {n} of {len(rows)} selected architectures met both practical thresholds and the paired-win criterion. "
                f"Of those, {strong} also met the interval criterion. **{both} of {len(rows)} confirmed on both packs.** These measurements describe the reference experiments."
            ),
            "",
            f"List the tasks with `python -m benchmark.autoresearch list --suite {suite}`. Give participants only exported packets.",
            "",
        ]
        for family, label in FAMILIES.items():
            subset = [row for row in rows if row[1].family == family]
            if not subset:
                continue
            extra = " Effect |" if suite == "interactions" else ""
            lines.extend(
                [
                    f"## {label}",
                    "",
                    f"| Task | Architecture question | Metric | Selected model vs starter |{extra}",
                    "|---|---|---|---|" + ("---|" if extra else ""),
                ]
            )
            for i, t, run, r, replication, ablations in subset:
                path = f"{t.track}/{t.family}/{t.slug}.md"
                suffix = f" {r['interactions']['test']['effect']} |" if extra else ""
                lines.append(
                    f"| `{t.id}` | [{title(t)}]({path}) | {METRICS[t.metric]} | {verdict(r)} |{suffix}"
                )
                files[f"{suite}/{path}"] = card(i, t, run, r, replication, ablations)
            lines.append("")
        if suite != "discovery":
            files[f"{suite}/README.md"] = "\n".join(lines)
    return files
