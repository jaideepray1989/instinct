"""Build the reader's index and case pages from the three published IdeaBench suites."""

import argparse
import ast
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PAGES = ROOT / "cases"
SUITES = {
    "archive/original": "WinningIdeaBench",
    "archive/slm": "SLM IdeaBench",
    "oss": "OSS IdeaBench",
}
# Section order is also the previous/next reading order. Source files keep their own order.
SECTIONS = {
    "recsys-ads-search": "Original ranking and search",
    "ml-bench": "Original machine learning tasks",
    "performance": "Original performance",
    "slm-architecture-quality": "Small model quality",
    "slm-architecture-performance": "Small model performance",
    "oss-ranking": "OSS recommendation and search",
    "oss-tabular": "OSS tabular modeling",
    "oss-vision": "OSS vision and representations",
    "oss-code": "OSS code modeling",
    "oss-runtime": "OSS CPU performance",
    "oss-storage": "OSS storage",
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
    def title(self):
        return self.guide["title"]


def read_rows(suite, file):
    path = f"{suite}/data/{file}.jsonl"
    rows = {}
    for line, text in enumerate((ROOT / path).read_text(encoding="utf-8").splitlines(), 1):
        if text.strip():
            row = json.loads(text, parse_float=Decimal)
            uid = row["id"]
            if uid in rows or not re.fullmatch(r"[a-z0-9-]+", uid):
                raise ValueError(f"{path} has a duplicate or invalid ID at line {line}")
            rows[uid] = (row, f"../{path}#L{line}")
    return rows


def load_cases():
    guide = json.loads((ROOT / "case_guide.json").read_text(encoding="utf-8"))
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
            c = Case(suite, rows["cases"], rows["answers"], guide[uid], links, rows.get("measurements"))
            if c.group not in SECTIONS or (not c.samples and not c.guide.get("finding")):
                raise ValueError(f"Missing section or finding for {uid}")
            groups[c.group].append(c)
    if seen != guide.keys():
        raise ValueError("Unused editorial entries in case_guide.json")
    return [c for group in SECTIONS for c in groups[group]]


def anchor(group):
    return SECTIONS[group].lower().replace(" ", "-")


def index(cases):
    sections = defaultdict(list)
    for c in cases:
        sections[c.group].append(c)
    lines = [
        "# IdeaBench case index",
        "",
        (
            f"Browse **{len(cases)} cases** by topic or search this page for a case ID. "
            "Each question opens a page with the problem, constraints, tested interventions, results and sources."
        ),
        "",
        (
            "**These pages reveal the answers.** For blind evaluations, use the "
            "[original](../archive/original/data/cases.jsonl), [small model](../archive/slm/data/cases.jsonl) "
            "or [OSS](../oss/data/cases.jsonl) prompts alone."
        ),
        "",
        "| Edition | Quality | Performance | Cases |",
        "|---|---|---|---:|",
    ]
    for suite, title in SUITES.items():
        row = [f"[{title}](../{suite}/README.md)"]
        for track in ("quality", "performance"):
            row.append(
                " · ".join(
                    f"[{SECTIONS[g]} ({len(entries)})](#{anchor(g)})"
                    for g, entries in sections.items()
                    if entries[0].suite == suite and entries[0].prompt["track"] == track
                )
            )
        row.append(str(sum(c.suite == suite for c in cases)))
        lines.append("| " + " | ".join(row) + " |")
    lines += [
        "",
        (
            "The archived studies report results under their own protocols. "
            "The OSS experiments include paired observations. Compare changes within each case. "
            "[Verification and scope](../README.md)"
        ),
    ]
    for group, entries in sections.items():
        lines += ["", f"## {SECTIONS[group]}", "", "| Case ID | Question | Metric |", "|---|---|---|"]
        for c in entries:
            metric = c.key["metric"].replace("CPU microseconds per call", "CPU µs per call")
            lines.append(f"| `{c.id}` | [{c.title}]({c.id}.md) | {metric} |")
        lines += ["", "[Back to the index](#ideabench-case-index)"]
    return "\n".join(lines) + "\n"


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
        metric = {"CPU microseconds per call": "CPU time per call", "payload bytes": "payload size"}.get(
            a["metric"], a["metric"]
        )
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
    exclusions = [f"- **{x['id']}** · {x['not_match']}" for x in a["interventions"] if x["not_match"]]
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
        return "Repository", protocol.split(" from ")[1].split(", in order")[0].split(", ")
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
                "Hardware and software details are in the [release record](../oss/data/release.json)."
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
        lines += [f"- [{src['title']}]({src['url']}) · {src['published']}", f"  - {src['locator']}"]
        for k, label in (("artifact_url", "Study data"), ("publication_date_url", "Publication record")):
            if k in src and src[k] != src["url"]:
                lines.append(f"- [{label}]({src[k]})")
    lines += [f"- [Case prompt]({c.links['cases']}) · [Answer key]({c.links['answers']})"]
    return lines


def page(cases, i):
    c = cases[i]
    p = c.prompt
    lines = [
        f"# {c.title}",
        "",
        (
            f"[Case index](README.md) › [{SECTIONS[c.group]}](README.md#{anchor(c.group)}) · "
            f"{p['track'].title()} · `{c.id}`"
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
    nav = ["[All cases](README.md)"]
    if i > 0:
        nav.insert(0, f"[← {cases[i - 1].id}]({cases[i - 1].id}.md)")
    if i + 1 < len(cases):
        nav.append(f"[{cases[i + 1].id} →]({cases[i + 1].id}.md)")
    return "\n".join([*lines, " · ".join(nav)]) + "\n"


def render():
    cases = load_cases()
    return {"README.md": index(cases), **{f"{c.id}.md": page(cases, i) for i, c in enumerate(cases)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check committed pages without writing")
    args = parser.parse_args()
    files = render()
    if not args.check:
        PAGES.mkdir(exist_ok=True)
    stale = {p.name for p in PAGES.glob("*.md")} - files.keys()
    for name, text in files.items():
        path = PAGES / name
        if path.exists() and path.read_text(encoding="utf-8") == text:
            continue
        if args.check:
            stale.add(name)
        else:
            path.write_text(text, encoding="utf-8")
    if stale:
        raise SystemExit("Unexpected or stale case pages: " + ", ".join(sorted(stale)))
    print(f"{'Verified' if args.check else 'Generated'} the index and {len(files) - 1} case pages.")


if __name__ == "__main__":
    main()
