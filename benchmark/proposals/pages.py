"""Build the reader's index and case pages from the three Research Proposals collections."""

import argparse
import ast
import json
import posixpath
import re
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PAGES = ROOT / "cases"
SUITES = {
    "archive/original": "Original archive",
    "archive/slm": "SLM archive",
    "oss": "OSS experiments",
}
# These folder names also determine the previous/next reading order.
TRACKS = {"quality": "quality", "performance": "perf"}
FAMILIES = {
    "slm": "Small language models (SLM)",
    "gr": "Generative retrieval and recommendation (GR)",
    "dnn": "Deep neural network rankers (DNN)",
    "llm": "Large language models (LLM)",
    "moe": "Mixture of experts (MoE)",
    "recsys": "Recommender systems",
    "ads": "Ads and click prediction",
    "search": "Search and reranking",
    "tabular": "Tabular models and forecasting",
    "vision": "Computer vision",
    "embeddings": "Embeddings and clustering",
    "audio": "Audio and speech",
    "nlp": "Text classification",
    "code": "Code models and tooling",
    "runtime": "CPU kernels and inference",
    "storage": "Storage and compression",
}
DESIGNS = {
    "leave_one_out": "Leave-one-out ablation",
    "head_to_head": "Head-to-head comparison",
    "add_one": "Each change compared with its control",
    "cumulative": "Successive changes in a pipeline",
    "sequential": "Successive versions compared with a shared baseline",
    "matched_head_to_head": "Matched head-to-head comparison",
    "matched_systems": "Matched complete systems",
}
# For these rows, a numeric scoring value alone would misrepresent the evidence.
QUALIFIERS = {
    ("q31-million-item-negatives", "B"): "derived estimate",
    ("q40-plants-in-plot-photos", "A"): "coded null",
    ("q40-plants-in-plot-photos", "B"): "coded null",
    ("q42-knee-mri-report-labels", "E"): "scored as zero",
    ("p15-all-reduce-suspect", "B"): "analytic bound",
}


def read_guide():
    return json.loads((ROOT / "case_guide.json").read_text(encoding="utf-8"))


def case_path(prompt, entry):
    """Return the same path for the case index and the OSS catalog."""
    family = entry["family"]
    if family not in FAMILIES:
        raise ValueError(f"Unknown family {family} for {prompt['id']}")
    return f"{TRACKS[prompt['track']]}/{family}/{prompt['id']}.md"


@dataclass
class Case:
    suite: str
    prompt: dict
    key: dict
    guide: dict
    links: dict
    samples: dict | None

    @property
    def id(self):
        return self.prompt["id"]

    @property
    def group(self):
        return self.prompt["group"]

    @property
    def path(self):
        return case_path(self.prompt, self.guide)

    @property
    def title(self):
        return self.guide["title"]


def read_rows(suite, file):
    path = f"{suite}/data/{file}.jsonl"
    rows = {}
    for line, text in enumerate(
        (ROOT / path).read_text(encoding="utf-8").splitlines(), 1
    ):
        if text.strip():
            row = json.loads(text, parse_float=Decimal)
            uid = row["id"]
            if uid in rows or not re.fullmatch(r"[a-z0-9-]+", uid):
                raise ValueError(f"{path} has a duplicate or invalid ID at line {line}")
            rows[uid] = (row, f"../../../{path}#L{line}")
    return rows


def load_cases():
    guide = read_guide()
    groups = defaultdict(list)
    seen = set()
    for suite in SUITES:
        files = ["cases", "answers"]
        if suite == "oss":
            files.append("measurements")
        data = {name: read_rows(suite, name) for name in files}
        ids = data["cases"].keys()
        if seen.intersection(ids) or any(rows.keys() != ids for rows in data.values()):
            raise ValueError(f"Duplicate or unmatched IDs in {suite}")
        seen.update(ids)
        for uid in ids:
            rows = {k: v[uid][0] for k, v in data.items()}
            links = {k: v[uid][1] for k, v in data.items()}
            c = Case(
                suite,
                rows["cases"],
                rows["answers"],
                guide[uid],
                links,
                rows.get("measurements"),
            )
            if not c.samples and not c.guide.get("finding"):
                raise ValueError(f"Missing finding for {uid}")
            groups[posixpath.dirname(c.path)].append(c)
    if seen != guide.keys():
        raise ValueError("Unused editorial entries in case_guide.json")
    return [
        c
        for track in TRACKS.values()
        for family in FAMILIES
        for c in groups.get(f"{track}/{family}", [])
    ]


def case_table(entries, local=False):
    lines = ["| Case ID | Question | Metric |", "|---|---|---|"]
    for c in entries:
        metric = c.key["metric"].replace("CPU microseconds per call", "CPU µs per call")
        link = posixpath.basename(c.path) if local else c.path
        lines.append(f"| `{c.id}` | [{c.title}]({link}) | {metric} |")
    return lines


def indexes(cases):
    """Keep a searchable list of every case plus an index in each GitHub folder."""
    folders = defaultdict(list)
    for c in cases:
        folders[c.prompt["track"], c.guide["family"]].append(c)
    counts = {track: sum(c.prompt["track"] == track for c in cases) for track in TRACKS}
    headings = [
        f"[{track.title()} ({counts[track]})]({folder}/README.md)"
        for track, folder in TRACKS.items()
    ]
    main = [
        "# Research Proposals",
        "",
        (
            f"Browse **{len(cases)} cases** by track and model family, or search this page for a case ID. "
            "Select a count to open that folder. Cases that span architectures are grouped by workload."
        ),
        "",
        (
            "**These pages reveal the answers.** For blind evaluations, use the "
            "[original](../archive/original/data/cases.jsonl), [small model](../archive/slm/data/cases.jsonl) "
            "or [OSS](../oss/data/cases.jsonl) prompts alone."
        ),
        "",
        "| Model family or workload | " + " | ".join(headings) + " |",
        "|---|---:|---:|",
    ]
    for family, label in FAMILIES.items():
        row = [label]
        for track, folder in TRACKS.items():
            cases_in_family = folders.get((track, family))
            row.append(
                f"[{len(cases_in_family)}]({folder}/{family}/README.md)"
                if cases_in_family
                else "—"
            )
        main.append("| " + " | ".join(row) + " |")
    main += [
        "",
        (
            "The archived studies report results under their own protocols. "
            "The OSS experiments include paired observations. Compare changes within each case. "
            "[Verification and data licenses](../README.md)"
        ),
    ]
    files = {}
    for track, folder in TRACKS.items():
        heading = track.title()
        main += ["", f"## {heading}"]
        overview = [
            f"# {heading} cases",
            "",
            f"[All cases](../README.md) · {counts[track]} cases",
            "",
            "| Folder | Model family or workload | Cases |",
            "|---|---|---:|",
        ]
        for family, label in FAMILIES.items():
            entries = folders.get((track, family))
            if not entries:
                continue
            overview.append(
                f"| [{family}]({family}/README.md) | {label} | {len(entries)} |"
            )
            family_index = f"{folder}/{family}/README.md"
            main += [
                "",
                f"### [{label}]({family_index})",
                "",
                *case_table(entries),
                "",
                "[Back to the index](#research-proposals)",
            ]
            detail = [
                f"# {heading} · {label}",
                "",
                f"[All cases](../../README.md) › [{heading}](../README.md) · {len(entries)} cases",
                "",
                *case_table(entries, local=True),
            ]
            files[family_index] = "\n".join(detail) + "\n"
        files[f"{folder}/README.md"] = "\n".join(overview) + "\n"
    files["README.md"] = "\n".join(main) + "\n"
    return files


def number(value, signed=False, places=None):
    # Use fixed-point text for small AUC changes such as 0.000004.
    n = Decimal(value)
    text = format(n, ",f" if places is None else f",.{places}f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return ("+" if signed and n > 0 else "") + text


def results(c):
    a = c.key
    timed = c.group == "oss-runtime"
    places = 3 if timed else None
    absolute = "baseline_value" in a
    lines = ["## Measured results", ""]
    if c.samples:
        best = next(x for x in a["interventions"] if x["id"] in a["winners"])
        direction = "higher" if a["metric_direction"] == "higher" else "lower"
        n = len(c.samples["values"]["base"])
        metric = {
            "CPU microseconds per call": "CPU time per call",
            "payload bytes": "payload size",
        }.get(a["metric"], a["metric"])
        unit = {"runtime": " µs", "storage": " bytes"}.get(c.samples["module"], "")
        # Round the summary to five significant digits, with exact effects below.
        before, after = (
            number(x, places=max(0, 4 - Decimal(x).adjusted()))
            for x in (a["baseline_value"], best["measured_value"])
        )
        metric = metric.removeprefix("mean ")
        movement = "rose" if direction == "higher" else "fell"
        lines += [
            (
                f"With **{best['name']}**, mean {metric} {movement} from {before}{unit} to {after}{unit}. "
                f"This intervention ranked first or tied for first in {c.samples['support']} of {n} paired observations."
            ),
            "",
            f"**Metric** · {a['metric']} ({direction} is better). Positive effects indicate improvement.",
        ]
    else:
        lines += [
            c.guide["finding"],
            "",
            f"- **Metric** · {a['metric']}",
            f"- **Comparison** · {DESIGNS[a['design']]}",
            f"- **Effect** · {a['effect_unit']}",
        ]
    if absolute:
        heading = "Mean" if c.samples else "Value"
        lines += [
            "",
            f"| ID | Intervention | {heading} | Effect |",
            "|---|---|---:|---:|",
            f"| — | {a['baseline_name']} | {number(a['baseline_value'], places=places)} | — |",
        ]
    else:
        lines += ["", "| ID | Intervention | Effect |", "|---|---|---:|"]
    for x in a["interventions"]:
        label = x["id"]
        cells = [label, x["name"]]
        if absolute:
            cells.append(number(x["measured_value"], places=places))
        if x["effect"] is None:
            effect = {
                "positive": "Improved, size unavailable",
                "negative": "Worsened, size unavailable",
                "unmeasured": "Unmeasured",
            }[x["direction"]]
        else:
            effect = number(x["effect"], signed=True, places=places)
            if (c.id, label) in QUALIFIERS:
                effect += f" ({QUALIFIERS[c.id, label]})"
        cells.append(effect)
        if label in a["winners"]:
            cells[1] = f"**{x['name']}** · Winner"
            cells[-1] = f"**{effect}**"
        lines.append("| " + " | ".join(t.replace("|", r"\|") for t in cells) + " |")
    if limits := c.guide.get("limits", a["notes"]):
        lines += ["", f"**Limits** · {limits}"]
    return lines


def interventions(a):
    lines = ["## Interventions", ""]
    for x in a["interventions"]:
        lines += [f"### {x['id']}. {x['name']}", "", x["match"], ""]
        if x.get("note"):
            lines += [x["note"], ""]
        if x.get("source_row") and not x["source_row"].startswith("measurements.jsonl"):
            lines += [f"*Source row* · {x['source_row']}", ""]
    exclusions = [
        f"- **{x['id']}** · {x['not_match']}"
        for x in a["interventions"]
        if x["not_match"]
    ]
    if exclusions or a.get("match_policy"):
        lines += [
            "<details>",
            "<summary>How the benchmark distinguishes similar proposals</summary>",
            "",
        ]
        if a.get("match_policy"):
            lines += [a["match_policy"], ""]
        if exclusions:
            lines += [
                "These examples do not qualify for the corresponding intervention.",
                "",
                *exclusions,
                "",
            ]
        lines += ["</details>", ""]
    return lines


def observations(m):
    """Use the labels recorded in the measurement protocol for each paired row."""
    protocol = m["protocol"]
    n = len(m["values"]["base"])
    if m["module"] == "runtime":
        return "Round", range(1, n + 1)
    if m["module"] == "storage":
        return "Shard", range(n)
    if m["module"] == "code":
        return "Fold (f)", range(n)
    if protocol.startswith("Real ModelGrove"):
        return "Repository", protocol.split(" from ")[1].split(", in order")[0].split(
            ", "
        )
    if m["module"] == "vision" and protocol.startswith("scikit-learn"):
        return "Fold", range(1, n + 1)
    seed_spec = re.search(r"seeds [(]?([0-9, and]+)", protocol)
    if seed_spec:
        return "Seed", re.findall(r"[0-9]+", seed_spec[1])
    return "Observation", range(1, n + 1)


def evidence(c):
    if not c.samples:
        if c.suite == "archive/slm":
            return ["## Study details", "", *["- " + s for s in c.key["evidence"]]]
        # These are source fragments, sometimes individual table cells. Keep their literal notation.
        return [
            "<details>",
            "<summary>Evidence excerpts from the archive</summary>",
            "",
            *[f"- `{s}`" for s in c.key["evidence"]],
            "",
            "</details>",
        ]
    m = c.samples
    values = m["values"]
    labels = [x["id"] for x in c.key["interventions"]]
    columns = ["base", *labels]
    lines = ["## Paired observations", "", m["protocol"], ""]
    if m["module"] == "runtime":
        lines += [
            (
                "Times are in microseconds per call, rounded to three decimal places. "
                "Hardware and software details are in the [release record](../../../oss/data/release.json)."
            ),
            "",
        ]
    axis, keys = observations(m)
    lines += [
        f"| {axis} | Baseline | " + " | ".join(labels) + " |",
        "|---|" + "---:|" * len(columns),
    ]
    for i, *row in zip(keys, *(values[k] for k in columns), strict=True):
        # Round individual readings for display only. The linked JSONL keeps full precision.
        cells = [number(v, places=3 if m["module"] == "runtime" else 9) for v in row]
        lines.append(f"| {i} | " + " | ".join(cells) + " |")
    return lines


@cache
def definitions(module):
    """Locate each experiment definition in the source snapshot checked by oss/bench.py."""
    source = ROOT / "oss" / "experiments" / f"{module}.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    return {
        node.value.args[0].value: f"#L{node.lineno}-L{node.end_lineno}"
        for node in ast.walk(tree)
        if isinstance(node, ast.Yield)
        and isinstance(node.value, ast.Call)
        and node.value.args
        and isinstance(node.value.args[0], ast.Constant)
    }


def sources(c):
    src = c.key["source"]
    lines = ["## Sources", ""]
    if c.samples:
        m = c.samples
        location = definitions(m["module"])[m["slug"]]
        lines += [
            f"- [Experiment code]({src['url']}{location}) · `{m['module']}.py` · `{m['slug']}` · {src['published']}",
            f"- [Full-precision measurements and protocol]({c.links['measurements']})",
        ]
    else:
        lines += [
            f"- [{src['title']}]({src['url']}) · {src['published']}",
            f"  - {src['locator']}",
        ]
        for k, label in (
            ("artifact_url", "Study data"),
            ("publication_date_url", "Publication record"),
        ):
            if k in src and src[k] != src["url"]:
                lines.append(f"- [{label}]({src[k]})")
    lines += [
        f"- [Case prompt]({c.links['cases']}) · [Answer key]({c.links['answers']})"
    ]
    if c.suite == "archive/original":
        credit = (
            "Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data "
            "under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), "
            "adding a title, a summary and a results table. "
            "The cited sources and quotations retain their own terms."
        )
        if c.id.startswith(("q37-", "q38-", "q39-")):
            credit += (
                " Measurements come from [autolab-ai/EV-estimation]"
                "(https://github.com/autolab-ai/EV-estimation) "
                "([MIT](../../../../../THIRD_PARTY.md), © 2026 Autolab AI)."
            )
        lines += ["", credit]
    elif c.suite == "archive/slm":
        lines += [
            "",
            (
                "The [SLM IdeaBench README](../../../archive/slm/README.md) specifies Apache 2.0 "
                "for code only. Redistribution rights for the case data remain unconfirmed."
            ),
        ]
    return lines


def page(cases, i):
    c = cases[i]
    p = c.prompt
    lines = [
        f"# {c.title}",
        "",
        (
            f"[Research Proposals](../../README.md) › [{p['track'].title()}](../README.md) › "
            f"[{FAMILIES[c.guide['family']]}](README.md) · {SUITES[c.suite]} · `{c.id}`"
        ),
        "",
        "## Problem",
        "",
        p["situation"],
        "",
        f"**Objective** · {p['objective']}",
        "",
        "### Constraints",
        "",
        *["- " + s for s in p["constraints"]],
        "",
        *results(c),
        "",
        *interventions(c.key),
        *evidence(c),
        "",
        *sources(c),
        "",
        "---",
        "",
    ]
    folder = posixpath.dirname(c.path)
    nav = ["[All cases](../../README.md)"]
    if i > 0:
        nav.insert(
            0, f"[← {cases[i - 1].id}]({posixpath.relpath(cases[i - 1].path, folder)})"
        )
    if i + 1 < len(cases):
        nav.append(
            f"[{cases[i + 1].id} →]({posixpath.relpath(cases[i + 1].path, folder)})"
        )
    return "\n".join([*lines, " · ".join(nav)]) + "\n"


def render():
    cases = load_cases()
    return {**indexes(cases), **{c.path: page(cases, i) for i, c in enumerate(cases)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Check committed pages without writing"
    )
    args = parser.parse_args()
    files = render()
    stale = {
        p.relative_to(PAGES).as_posix() for p in PAGES.rglob("*.md")
    } - files.keys()
    for name, text in files.items():
        path = PAGES / name
        if path.exists() and path.read_text(encoding="utf-8") == text:
            continue
        if args.check:
            stale.add(name)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
    if stale:
        raise SystemExit("Unexpected or stale case pages: " + ", ".join(sorted(stale)))
    n = sum(posixpath.basename(name) == "README.md" for name in files)
    print(
        f"{'Verified' if args.check else 'Generated'} {n} indexes and {len(files) - n} case pages."
    )


if __name__ == "__main__":
    main()
