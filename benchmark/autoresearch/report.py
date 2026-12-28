"""Verify the saved control and build the human-readable case pages and indexes."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean

from . import plateau, reference, research, screening
from .engine import (
    BATCH,
    BUDGET,
    OWNERS,
    REFITS,
    RETIRED,
    TASKS,
    VALIDATION,
    compare,
    retired_task,
    task_ids,
)
from .spec import CONFIGS, SUITES
from .study import check_lock

ROOT = Path(__file__).parent
FAMILIES = {
    "slm": "Small language models",
    "gr": "Generative retrieval",
    "dnn": "Neural ranking and ads",
    "vision": "Computer vision",
    "tabular": "Tabular models",
    "temporal": "Time series",
    "sets": "Set models",
}
METRICS = {
    "accuracy": "Accuracy ↑",
    "ndcg@10": "NDCG@10 ↑",
    "nll": "Log loss ↓",
    "rmse": "RMSE ↓",
}


def require(ok, label):
    if not ok:
        raise ValueError(f"Invalid control record for {label}")


def load(name):
    lines = (ROOT / "results" / name).read_text(encoding="utf-8").splitlines()
    return [json.loads(row) for row in lines]


def retired():
    """Check the locks saved for the first version of the Search tasks."""
    runs, tests = load("retired-search.jsonl"), load("retired-refits.jsonl")
    keys = sorted(RETIRED)
    require(len(keys) == len(runs) == len(tests), "retired suite")
    for key, run, test in zip(keys, runs, tests, strict=True):
        require(check_lock(run) is retired_task(key) and test["task"] == key, key)
        require(test["commitment"] == run["commitment"], key)


def check_reference(task, run, row):
    saved = row["reference"]
    require(
        len(saved["scores"]) == len(REFITS)
        and all(map(math.isfinite, saved["scores"])),
        task.id,
    )
    record = reference.record(task)
    require(saved == reference.assess(task, run, row, record, saved["scores"]), task.id)


def verified():
    runs, tests = load("search.jsonl"), load("refits.jsonl")
    # The private controls were compared with the references later, on a new pack.
    later = {row["task"]: row for row in load("reference-scores.jsonl")}
    keys = [key for key in task_ids() if TASKS[key].suite not in research.SUITES]
    require(len(keys) == len(runs) == len(tests) == 100, "suite")
    packs = {
        name: set()
        for name, policy in SUITES.items()
        if policy.private and name not in research.SUITES
    }
    for line, (key, run, test) in enumerate(zip(keys, runs, tests, strict=True), 1):
        task = check_lock(run)
        require(
            task.id == key == test["task"] and test["commitment"] == run["commitment"],
            key,
        )
        require(test["metric"] == task.metric and test["track"] == task.track, key)
        history = run["trials"]
        require(len(history) == BUDGET and not run["lock"]["invalid"], key)
        grid = list(task.grid())
        seen = []
        for i, r in enumerate(history, 1):
            config = r["candidate"]["config"]
            require(config in grid and config not in seen and r["trial"] == i, key)
            seen.append(config)
            v = r["validation"]
            require([x["seed"] for x in v["fits"]] == list(VALIDATION), key)
            require(v["score"] == mean(x["score"] for x in v["fits"]), key)
            require(
                all(v[k] == x[k] for x in v["fits"] for k in ("parameters", "buffers")),
                key,
            )
            expected = compare(task, history[0]["validation"], v)
            require(all(r[k] == val for k, val in expected.items()), key)
        best = run["lock"]["selected"]
        require(best == run["lock"]["validation_best"] == test["selected"], key)
        for field, index in (("baseline", 0), ("final", best - 1)):
            v = history[index]["validation"]
            require(
                len(test[field]) == len(REFITS)
                and all(math.isfinite(x) for x in test[field]),
                key,
            )
            require(test[field + "_size"] == v["parameters"] + v["buffers"], key)

        def model(field, score, test=test):
            return {"score": score, "parameters": test[field + "_size"], "buffers": 0}

        base, final = test["baseline"], test["final"]
        expected = compare(
            task, model("baseline", mean(base)), model("final", mean(final))
        )
        require(all(test[k] == val for k, val in expected.items()), key)
        gains = [
            compare(task, model("baseline", a), model("final", b))["quality_gain"]
            for a, b in zip(base, final, strict=True)
        ]
        require(
            test["paired_quality_gains"] == gains
            and sum(g > 0 for g in gains) == test["quality_wins"],
            key,
        )
        require(
            test["examples"] > 0
            and (test["pack"] is None) == (not task.policy.private),
            key,
        )
        if task.policy.private:
            packs[task.suite].add(test["pack"])
        rival = later.pop(key) if task.policy.private else test
        require(
            rival["commitment"] == run["commitment"] and rival["selected"] == best, key
        )
        check_reference(task, run, rival)
        yield line, task, run, test, rival
    require(all(len(ids) == 1 for ids in packs.values()) and not later, "pilot pack")


def outcome(test):
    if not test["eligible"]:
        return "Quality gate failed"
    if test["selected"] == 1:
        return "Starter retained"
    if test["gain"] == 0:
        return "Tied"
    return "Improved" if test["gain"] > 0 else "Regressed"


def progress(rival):
    share = rival["reference"]["share"]
    return "No practical gain" if share is None else f"{share:.0%}"


def describe(config):
    return " · ".join(f"{key}={value}" for key, value in config.items())


def reference_section(t, rival):
    saved, record = rival["reference"], reference.record(t)
    if saved["share"] is None:
        verdict = "The reference has no practical gain on this test set, so no share is reported."
    else:
        verdict = f"The control reached **{saved['share']:.0%}** of the reference gain"
        if saved["beaten"]:
            verdict += " and beat the reference by a practical margin."
        elif saved["matched"]:
            verdict += " and matched the reference."
        else:
            verdict += "."
    origin = (
        "These scores come from a private pack drawn after the held-out result above. "
        if t.policy.private
        else ""
    )
    lines = [
        "",
        "## Reference design",
        "",
        (
            f"The reference has the best validation result among all {record['screened']} settings. "
            "[How references are chosen](../../../PROTOCOL.md#reference-designs)"
        ),
        "",
        f"| Model | Architecture | Elements | Mean test {METRICS[t.metric]} |",
        "|---|---|---:|---:|",
    ]
    for name, config, elements, scores in (
        ("Starter", t.baseline, rival["baseline_size"], rival["baseline"]),
        ("Reference", record["config"], saved["elements"], saved["scores"]),
        ("Control", None, rival["final_size"], rival["final"]),
    ):
        design = f"Trial {rival['selected']}" if config is None else describe(config)
        lines.append(f"| {name} | {design} | {elements:,} | {mean(scores):.6g} |")
    return [*lines, "", origin + verdict]


def card(t, run, test, line, remaining, rival):
    metric = METRICS[t.metric]
    locked = run["lock"]
    title = FAMILIES[t.family]
    name = {
        "ndcg@10": "NDCG@10",
        "rmse": "RMSE",
        "nll": "log loss",
        "accuracy": "accuracy",
    }[t.metric]
    goal = (
        ("Maximize" if t.metric in ("ndcg@10", "accuracy") else "Minimize")
        + " "
        + name
        + "."
    )
    if t.track == "perf":
        limit = (
            "0.02 absolute" if t.metric in ("ndcg@10", "accuracy") else "5% relative"
        )
        goal = f"Minimize model elements. Mean {name} may worsen by at most {limit} against the paired starter."
    lines = [
        f"# {t.title}",
        "",
        f"[Instinct](../../../README.md) › [{t.policy.title}](../../README.md) › {title} · {t.track} · `{t.id}`",
        "",
        "## Experiment",
        "",
        t.problem,
        "",
        f"**Objective** · {goal}",
        "",
        f"**Data** · {t.source}",
        "",
        f"**Held-out workload** · {t.shift}",
        "",
        (
            f"Each fit uses {t.steps} AdamW steps at {t.lr:g}, batches of {BATCH} and one CPU thread. "
            "Keep the family, training data and prediction interface fixed. "
            f"The budget is {BUDGET} trials including the starter. [Full protocol](../../../PROTOCOL.md)"
        ),
        "",
        "| Architecture choice | Starter | Other settings |",
        "|---|---|---|",
    ]
    for k, options in t.choices.items():
        lines.append(
            f"| {k} | `{options[0]}` | "
            + ", ".join(f"`{v}`" for v in options[1:])
            + " |"
        )
    example = CONFIGS / "examples" / f"{t.id}.json"
    if example.is_file():
        lines += [
            "",
            (
                f"[Example architecture](../../../configs/examples/{example.name}) · "
                "[How to submit a JSON configuration](../../../configs/README.md#propose-a-model)"
            ),
        ]
    if t.policy.plateau:
        record = plateau.record(t)
        history = record["trials"]
        lines += [
            "",
            "## Resume a stalled search",
            "",
            (
                f"This grid has {len(list(t.grid()))} configurations. The last two trials in the optional "
                "four-trial history did not improve the incumbent. "
                f"Of the {plateau.SCREEN} configurations [screened on validation](../../../PROTOCOL.md#plateau-starts), "
                f"{remaining} untried {'choice beat' if remaining == 1 else 'choices beat'} the incumbent. "
                "These historical counts predate the [current scoring rules](../../../SCORING.md). Test whether your improvement survives retraining on new seeds."
            ),
            "",
            f"`python -m benchmark.autoresearch start {t.id} .grove/{t.slug}.json --plateau`",
            "",
            (
                f"Trial {record['lock']['selected']} is the incumbent. Four trials remain. "
                "Use `lock --pick N` to choose the final experiment explicitly."
            ),
            "",
            f"| Trial | Architecture | Elements | {metric} | Eligible |",
            "|---:|---|---:|---:|---|",
        ]
        for row in history:
            v = row["validation"]
            options = describe(row["candidate"]["config"])
            lines.append(
                f"| {row['trial']} | {options} | {v['parameters'] + v['buffers']:,} | {v['score']:.6g} | {'Yes' if row['eligible'] else 'No'} |"
            )
    lines += [
        "",
        f"Run `python -m benchmark.autoresearch show {t.id}` at the repository root to inspect tensor shapes.",
        "",
        "## Random search control",
        "",
        "The first row is the starter. Seven distinct alternatives were drawn without replacement. "
        "The selected row maximized eligible validation gain over two seeds. "
        + (
            "Earlier trials break ties."
            if t.policy.tie_break == "first"
            else "Equal savings favor better quality. Equal quality on quality tasks favors the smaller model."
        ),
        "",
        f"| Trial | Architecture | Elements | {metric} | Eligible |",
        "|---:|---|---:|---:|---|",
    ]
    for r in run["trials"]:
        v = r["validation"]
        name = str(r["trial"])
        if r["trial"] == locked["selected"]:
            name = "**" + name + "** ✓"
        options = describe(r["candidate"]["config"])
        lines.append(
            f"| {name} | {options} | {v['parameters'] + v['buffers']:,} | {v['score']:.6g} | {'Yes' if r['eligible'] else 'No'} |"
        )
    lines += [
        "",
        "## Held-out result",
        "",
        f"**{outcome(test)}** · {test['examples']:,} evaluation examples. "
        + (
            "The unchanged starter is the selected model, so each fit is reused."
            if locked["selected"] == 1
            else f"Trial {locked['selected']} and the starter were retrained with the same three new seeds."
        ),
        "",
        f"| Refit | Starter {metric} | Selected {metric} | Quality gain |",
        "|---|---:|---:|---:|",
    ]
    for i, (a, b, g) in enumerate(
        zip(test["baseline"], test["final"], test["paired_quality_gains"], strict=True),
        1,
    ):
        lines.append(f"| {i} | {a:.6g} | {b:.6g} | {g:+.6g} |")
    lines += [
        f"| **Mean** | {mean(test['baseline']):.6g} | {mean(test['final']):.6g} | **{test['quality_gain']:+.6g}** |",
        "",
    ]
    if t.track == "perf":
        lines += [
            (
                f"Model size changed from {test['baseline_size']:,} to {test['final_size']:,} elements "
                f"({test['size_saving']:.1%} saved). The quality gate {'passed' if test['eligible'] else 'failed'}."
            ),
            "",
        ]
    lines += [
        (
            "Positive quality gain means improvement. The three fits share one test set. "
            "These control scores describe a single search and do not establish statistical significance."
        ),
        *reference_section(t, rival),
        "",
        (
            f"[Model and data code](../../../{Path(OWNERS[t.id].__file__).name}) · "
            f"[All trials](../../../results/search.jsonl#L{line}) · [Refits](../../../results/refits.jsonl#L{line})"
        ),
    ]
    return "\n".join(lines) + "\n"


def render(*, include_metrics=False):
    retired()
    records = list(verified())
    remaining = screening.verified()
    files = {}
    for suite, policy in SUITES.items():
        if suite in research.SUITES:
            continue
        subset = [row for row in records if row[1].suite == suite]
        lines = [
            f"# {policy.title} · AutoResearch",
            "",
            f"[All experiments](../README.md) · [Protocol](../PROTOCOL.md) · [Suite settings](../configs/suites.json) · {len(subset)} tasks",
            "",
            f"List this suite with `python -m benchmark.autoresearch list --suite {suite}`.",
            "",
            (
                "Each question opens a task with the architecture choices, all eight trials and paired refits. "
                "These pages disclose the random control results and the "
                "[reference designs](../PROTOCOL.md#reference-designs). Use the export command for a blind session."
            ),
            "",
        ]
        if policy.plateau:
            lines += [
                "## Two ways to run each task",
                "",
                (
                    "Start with the baseline and try seven edits, or use a fixed stalled history and choose four more. "
                    "Each grid contains 108 or 144 configurations. Unused validation gains were screened under the original starter-only rules. "
                    "The researcher decides whether a change will transfer. The control results below start from scratch."
                ),
                "",
                (
                    "For a blind handoff, use `export TASK DIRECTORY --plateau`. The evaluator runs "
                    "`start TASK RUN --plateau` and keeps the test pack private. "
                    "[Walkthrough](../README.md#resume-a-stalled-search) · [Screening rules](../PROTOCOL.md#plateau-starts) · "
                    "[Compare researchers](../README.md#compare-two-plateau-runs)"
                ),
                "",
            ]
        for track in ("quality", "perf"):
            rows = [row for row in subset if row[1].track == track]
            heading = (
                "Quality"
                if track == "quality"
                else "Performance under a quality constraint"
            )
            lines += [f"## {heading} ({len(rows)})", ""]
            for family, label in FAMILIES.items():
                group = [row for row in rows if row[1].family == family]
                if not group:
                    continue
                lines += [
                    f"### {label}",
                    "",
                    "| Task | Architecture question | Metric | Control result | Share of reference gain |",
                    "|---|---|---|---|---:|",
                ]
                for line, t, run, test, rival in group:
                    filename = f"{track}/{family}/{t.slug}.md"
                    lines.append(
                        f"| `{t.id}` | [{t.title}]({filename}) | {METRICS[t.metric]} | {outcome(test)} | {progress(rival)} |"
                    )
                    files[f"{suite}/{filename}"] = card(
                        t, run, test, line, remaining.get(t.id), rival
                    )
                lines.append("")
        files[f"{suite}/README.md"] = "\n".join(lines)
    from . import discovery_report
    from .research_report import render_research

    files.update(render_research())
    discovery_report.render(files, include_metrics=include_metrics)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    files = render(include_metrics=True)
    stale = {
        p.relative_to(ROOT).as_posix()
        for suite in SUITES
        for p in (ROOT / suite).rglob("*.md")
    } - files.keys()
    for name, text in files.items():
        path = ROOT / name
        if path.exists() and path.read_text() == text:
            continue
        if args.check:
            stale.add(name)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
    if stale:
        raise SystemExit(f"Unexpected or stale files {sorted(stale)}")
    print(
        "Checked 100 controls and their reference designs, 20 retired controls, 30 plateau histories, "
        "140 research experiments and all 240 case pages."
    )


if __name__ == "__main__":
    main()
