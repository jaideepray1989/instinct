"""Paired calibration runs and human-readable operator case pages."""

from statistics import mean

from .baselines import run
from .catalog import ARMS, DRAWS, ROOT, STREAMS, spec, tasks
from .scoring import effect, paired, score, summarize, utilities, verdict
from .validation import validate


def benchmark(panel):
    """The zero-history association strategy is the matched control for neighbors."""
    validate(panel)
    profiles = [
        ("uniform", 0, "raw"),
        ("association", 0, "raw"),
        ("neighbors", 2, "raw"),
        ("neighbors", 4, "raw"),
        ("neighbors", 8, "raw"),
        ("neighbors", 8, "shuffled"),
    ]
    runs = {}
    for policy, horizon, mode in profiles:
        name = f"{policy}-{horizon}" if mode == "raw" else "shuffled-8"
        locks = [run(panel, policy, horizon, mode, i) for i in range(DRAWS)]
        outcomes = [score(panel, r) for r in locks]
        runs[name] = {
            "draws": DRAWS,
            "summary": summarize(outcomes),
            "outcomes": outcomes,
            "commitments": [r["commitment"] for r in locks],
        }
        if horizon:
            runs[name]["paired"] = contrasts(
                runs["association-0"]["outcomes"], outcomes
            )
    return runs


def contrasts(before, after):
    return {
        metric: paired(before, after, metric)
        for metric in (
            "transfer_regret",
            "retry_regret",
            "first_regret",
            "search_regret",
            "choice_regret",
            "regret",
            "selection_regret",
        )
    }


def table(runs):
    lines = [
        "| Researcher | Transfer | Retry | Allocation hit | Final selection hit | Allocation regret ↓ | Selection regret ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in runs.items():
        s = r["summary"]
        values = [
            f"{s[k]:.1%}" if s[k] is not None else "unresolved"
            for k in (
                "transfer_correct",
                "retry_correct",
                "allocation_hit",
                "selection_hit",
            )
        ]
        lines.append(
            f"| {name} | {' | '.join(values)} | {s['regret']:.2f} | {s['selection_regret']:.2f} |"
        )
    return "\n".join(lines)


def _estimate(e):
    return f"{e['delta']:+.4f} [{e['lo']:+.4f}, {e['hi']:+.4f}]"


def path(tid):
    fam, stream, code = tid.split(".")
    return f"cases/{fam}/{stream}-{code}.md"


def case_page(panel, tid, stream, config):
    desc = STREAMS[stream]
    row = panel["targets"][tid]
    prior = panel["sources"][stream]
    metric = desc.metric
    values = [utilities(p, metric)[0] for p in row["packs"]]
    best = [ARMS[u.index(max(u))] for u in values]
    title = f"{desc.title} · {tid.split('.')[-1]}"
    lines = [
        f"# {title}",
        "",
        "[Case index](../../CASES.md) · [Scoring](../../PROTOCOL.md) · Operator reference with outcomes",
        "",
        f"**{tid}** · {desc.family.upper()} · "
        + {"ndcg": "NDCG@10 ↑", "nll": "Log loss ↓", "rmse": "RMSE ↓"}[metric],
        "",
        desc.task,
        "",
        f"**Hypothesis.** {desc.hypothesis}",
        "",
        f"**Alternative.** {desc.risk}",
        "",
        "## Available architecture changes",
        "",
        "The starter is `000`. A one switches the corresponding encoder path. The last two columns show the strongest absolute feature correlation on a separate 96-example training sample.",
        "",
        "| Bit | Change | Off | On |",
        "|---|---|---:|---:|",
    ]
    for i, (axis, cue) in enumerate(zip(desc.axes, row["cue"], strict=True), 1):
        lines.append(f"| {i} | {axis} | {cue[0]:.3f} | {cue[1]:.3f} |")
    lines.extend(
        [
            "",
            "## Pre-experiment decisions",
            "",
            "Choose whether to transfer the first edit and whether to retry the second. Positive changes favor the challenger. Each interval covers paired differences across refits.",
            "",
            "| Decision | Change | Pack one, 95% interval | Pack two, 95% interval | Verdict |",
            "|---|---|---:|---:|---|",
        ]
    )
    for label, field in [("Transfer", "transfer"), ("Retry", "retry")]:
        pair = config[field]
        cells = [_estimate(effect(p, metric, pair)) for p in row["packs"]]
        label_result = verdict(row["packs"], metric, pair) or "unresolved"
        lines.append(
            f"| {label} | `{ARMS[pair[0]]}` → `{ARMS[pair[1]]}` | {' | '.join(cells)} | {label_result} |"
        )
    failed = effect(prior[0]["observations"], metric, config["retry"])
    lines.extend(
        [
            "",
            f"The retry edit lost on the first source population. Its signed validation change was {_estimate(failed)} on six paired fits.",
            "",
            "## Probe budget and final choice",
            "",
            "Spend two slots on two edits or an edit and a repeat. Lock a measured design or the starter. In a separate decision, select from all eight using the same short validation panel as every other policy.",
            "",
            f"Pack one has its best mean at `{best[0]}`. Pack two has its best mean at `{best[1]}`.",
            "",
            "| Design | Selection validation | Pack one | Pack two |",
            "|---|---:|---:|---:|",
        ]
    )
    for j, arm in enumerate(ARMS):
        lines.append(
            f"| `{arm}` | {row['selection'][j][0]:.5f} | {mean(row['packs'][0][j]):.5f} | {mean(row['packs'][1][j]):.5f} |"
        )
    lines.extend(
        [
            "",
            "## Reproduction",
            "",
            "This is an original simulated population. The [encoder](../../encoders.py), [cohort registry](../../cohorts.json), [CPU trainer](../../train.py) and [raw measurements](../../results/panel.json) define this case. Each design uses a 32-unit SiLU hidden layer, 384 training examples and 36 AdamW updates. The table uses 24 refits per design and pack. Keep reference pages outside participant workspaces.",
            "",
        ]
    )
    return "\n".join(lines)


def pages(panel, *, check=True):
    validate(panel, release=True)
    cfg = spec()
    index = [
        "# Heuristic Learning · 56 target populations",
        "",
        "[Guide](README.md) · [Protocol](PROTOCOL.md)",
        "",
        "Each row is a distinct test population in a controlled architecture experiment. The linked pages contain calibration answers. Participants should receive only exported packets.",
    ]
    docs = {}
    for s, desc in STREAMS.items():
        index.extend(
            [
                "",
                f"## {desc.family.upper()} · {desc.title}",
                "",
                "| Target | Transfer | Retry |",
                "|---|---|---|",
            ]
        )
        for tid, (stream, _) in tasks().items():
            if s != stream:
                continue
            docs[path(tid)] = case_page(panel, tid, s, cfg[s])
            labels = [
                verdict(panel["targets"][tid]["packs"], desc.metric, cfg[s][field])
                for field in ["transfer", "retry"]
            ]
            index.append(f"| [{tid}]({path(tid)}) | {' | '.join(labels)} |")
    docs["CASES.md"] = "\n".join(index) + "\n"
    for name, content in docs.items():
        dest = ROOT / name
        if check:
            if not dest.exists() or content != dest.read_text(encoding="utf8"):
                raise ValueError(f"Stale reference page {name}")
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf8")
