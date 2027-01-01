"""Build the searchable offline manual from a source checkout."""

import json
import shutil
from html import escape
from string import Template

from core import __version__
from scripts.check_docs import ROOT, check, documents
from scripts.render_docs import render
from scripts.scorecard import POLICIES, scorecard

NAVIGATION = {
    "Start here": [
        ("Overview", "../../START.html"),
        ("Quickstart", "docs/quickstart.html"),
        ("Evaluate an agent", "docs/agent-evaluation.html"),
        ("Blind evaluation", "docs/evaluation.html"),
        ("Architecture example", "docs/architecture-example.html"),
        ("Leaderboard", "LEADERBOARD.html"),
        ("Technical report", "docs/technical-report.html"),
        ("Results", "docs/results.html"),
    ],
    "Benchmarks": [
        ("AutoResearch", "benchmark/autoresearch/README.html"),
        ("Research Proposals", "benchmark/proposals/cases/README.html"),
        ("Hard Discovery", "benchmark/autoresearch/discovery/README.html"),
        ("Scoring", "benchmark/autoresearch/SCORING.html"),
    ],
    "Experiment memory": [
        ("Assistant", "docs/assistant.html"),
        ("Python API", "MEMORY.html"),
        ("Reflection", "REFLECT.html"),
        ("Ranked memory", "docs/ranked-memory.html"),
        ("Complementary ideas", "benchmark/combined/COMPLEMENTARY.html"),
        ("Astra Max results", "results/complementary/README.html"),
        ("Utility ranking", "benchmark/combined/UTILITY.html"),
        ("Learning curve", "results/utility/README.html"),
    ],
    "Project": [
        ("Documentation", "docs/index.html"),
        ("Contributing", "CONTRIBUTING.html"),
        ("Security", "SECURITY.html"),
        ("Release checks", "docs/release.html"),
    ],
}


def navigation(base, current):
    html = []
    for heading, links in NAVIGATION.items():
        html.append(f"<b>{heading}</b>")
        for label, path in links:
            active = ' aria-current="page"' if current == path else ""
            html.append(f'<a href="{base}{path}"{active}>{label}</a>')
    return "".join(html)


def scores():
    data = scorecard()
    labels = [
        "Plain Max",
        "Independent generation",
        "Existing memory",
        "Complementary generation",
    ]
    rows = []
    for policy, label in zip(POLICIES, labels, strict=True):
        d = data["discovery"]["policies"][policy]
        p = data["plans"]["policies"][policy]
        rows.append(
            f"<tr><td>{label}</td><td>{d['confirmed']}/50</td>"
            f"<td>{d['points']:.2f}</td><td>{p['expanded']}/175</td></tr>"
        )
    return "".join(rows)


def build():
    _, _, errors = check()
    if errors:
        raise SystemExit("\n".join(errors))
    source = ROOT / "docs" / "manual"
    target = ROOT / "build" / "manual"
    target.mkdir(parents=True, exist_ok=True)
    template = Template((source / "page.html").read_text(encoding="utf-8"))

    def write(path, title, article):
        base = (
            "build/manual/" if path == "../../START.html" else "../" * path.count("/")
        )
        contents = template.substitute(
            title=escape(title),
            version=__version__,
            base=base,
            article=article,
            navigation=navigation(base, path),
        )
        output = target / path
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(contents, encoding="utf-8")

    for name in ("manual.css", "manual.js"):
        shutil.copyfile(source / name, target / name)
    catalog = []
    for page in sorted(documents(ROOT)):
        path = page.relative_to(ROOT)
        title, html = render(page, ROOT)
        url = path.with_suffix(".html").as_posix()
        write(url, title, html)
        # Dotted task IDs omit the track directory.
        keys = path.with_suffix("").as_posix().split("/")
        catalog.append(
            [
                title,
                url,
                ".".join(k for k in keys if k not in {"quality", "perf"})
                + " "
                + " ".join(keys),
            ]
        )
    (target / "catalog.js").write_text(
        "window.instinctPages = " + json.dumps(catalog, ensure_ascii=True) + ";\n",
        encoding="utf-8",
    )
    home = Template((source / "home.html").read_text(encoding="utf-8"))
    write("../../START.html", "Overview", home.substitute(scores=scores()))
    for links in NAVIGATION.values():
        for _, url in links:
            if not (target / url).is_file():
                raise ValueError(f"Missing navigation target {url}")
    print(f"Indexed {len(catalog)} pages. Open START.html from the checkout root.")


if __name__ == "__main__":
    build()
