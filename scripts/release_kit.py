"""Package the curated benchmark and saved scorecards from committed files at HEAD."""

import argparse
import hashlib
import io
import posixpath
import re
import subprocess
import tarfile
from pathlib import Path
from urllib.parse import unquote, urlsplit
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from scripts.check_docs import LINK, ROOT

GITHUB = "https://github.com/jaideepray1989/instinct"
SUITES = {
    "search": 20,
    "transfer": 50,
    "plateau": 30,
    "diagnosis": 50,
    "discovery": 50,
    "interactions": 40,
}

# No recursive copies. The only variable paths are the six sets of task pages.
INCLUDE = {
    "": "CITATION.cff CITATION.bib LICENSE THIRD_PARTY.md SECURITY.md LEADERBOARD.md",
    "docs/": "kit.md architecture-example.md evaluation.md technical-report.md instinct-report.pdf report/build.py",
    "examples/": "architecture_example.py",
    "scripts/": """
        scorecard.py utility_scorecard.py unified_scorecard.py leaderboard.py
        check_docs.py validate_oss.py
    """,
    "modelgrove/": "graph.py memory/records.py memory/selective.py memory/utility_ranker.py",
    "benchmark/autoresearch/": """
        README.md BASELINES.md DISCOVERY.md PROTOCOL.md RESEARCH.md SCORING.md
        __init__.py __main__.py baselines.py challenge.py compare.py control.py
        diagnosis.py discovery.py discovery_replay.py discovery_report.py engine.py
        example.py incumbents.py interactions.py judge.py language.py participant.py
        plateau.py plateau_perception.py plateau_sequence.py plateau_structured.py
        recsys.py report.py requirements.txt research.py research_report.py resources.py
        scoring.py screening.py spec.py structured.py study.py validate_research.py
        vision.py discovery/candidates.jsonl discovery/proposals.jsonl
    """,
    "benchmark/autoresearch/configs/": """
        README.md discovery.json protocol.json scoring.json suites.json
        examples/plateau.slm.operator.json examples/plateau.slm.statement.json
        examples/search.dnn.ad-fields.json examples/transfer.gr.cross-store.json
    """,
    "benchmark/autoresearch/results/": """
        diagnosis-ablations.jsonl discovery-hard/receipts.json discovery-hard/refits.jsonl
        discovery-hard/sessions.jsonl discovery-hard/summary.json discovery-incumbents.jsonl
        legacy-protocols.json plateau-probes.jsonl plateaus.jsonl refits.jsonl
        research-receipts.json research-refits.jsonl research-replication.jsonl
        research-search.jsonl search.jsonl
    """,
    "benchmark/proposals/oss/": """
        README.md requirements.txt catalog.md data/cases.jsonl data/answers.jsonl
        data/measurements.jsonl data/judge_gold.jsonl data/release.json
    """,
    "results/complementary/": "README.md discovery.csv plans.csv summary.json",
    "results/utility/": """
        README.md discovery.csv plans.csv summary.json decisions.csv
        learning-curve.svg judging.json pool.csv
    """,
    "results/unified/": "README.md discovery.csv plans.csv summary.json decisions.csv learning-curve.svg",
}


def selected_paths(tracked):
    files = {
        folder + name for folder, names in INCLUDE.items() for name in names.split()
    }
    for suite, count in SUITES.items():
        prefix = f"benchmark/autoresearch/{suite}/"
        files.add(prefix + "README.md")
        page = re.compile(
            prefix
            + r"(quality|perf)/(dnn|gr|sets|slm|tabular|temporal|vision)/[a-z0-9-]+\.md"
        )
        tasks = set(filter(page.fullmatch, tracked))
        if len(tasks) != count:
            raise ValueError(
                f"Expected {count} task pages for {suite}, found {len(tasks)}"
            )
        files.update(tasks)
    missing = files - tracked
    if missing:
        raise ValueError("Missing committed files: " + ", ".join(sorted(missing)))
    return files


def snapshot(root):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root)

    revision = git("rev-parse", "--verify", "HEAD").decode().strip()
    tracked = set(git("ls-tree", "-rz", "--name-only", revision).decode().split("\0"))
    names = selected_paths(tracked)
    source = git("archive", "--format=tar", revision, "--", *sorted(names))
    files = {}
    with tarfile.open(fileobj=io.BytesIO(source), mode="r:") as archive:
        for entry in archive:
            if entry.isdir():
                continue
            if not entry.isfile() or entry.name not in names:
                raise ValueError(f"Unexpected Git archive entry {entry.name}")
            files[entry.name] = archive.extractfile(entry).read()
    if files.keys() != names:
        raise ValueError("Git archive is missing required kit files")
    return revision, files


def document(name, body, files, version):
    """Keep local links relative, including when moving docs/kit.md to README.md."""
    text = body.decode("utf-8")
    source = "docs/kit.md" if name == "README.md" else name
    if name in {
        "benchmark/autoresearch/README.md",
        "benchmark/autoresearch/BASELINES.md",
        "benchmark/autoresearch/DISCOVERY.md",
        "benchmark/autoresearch/RESEARCH.md",
    }:
        title, _, rest = text.partition("\n")
        text = (
            title
            + "\n\n**Benchmark kit.** Developer tests and batch runs that include "
            "either retrieval task require the full checkout. "
            "See the [kit guide](../../README.md#train-and-score-a-model).\n" + rest
        )
    if name == "docs/evaluation.md":
        text = text.replace("git rev-parse HEAD", "cat REVISION")
        text = text.replace(
            "python benchmark/proposals/oss/bench.py validate",
            "python -m scripts.validate_oss",
        )
        text = text.replace(
            "For a live test,",
            "**The live commands below require the full research checkout.** For a live test,",
        )
    if name == "benchmark/proposals/oss/README.md":
        text = text.split("## Verify the saved snapshot")[0] + (
            "## Verify the saved snapshot\n\n"
            "From the kit root run `python -m scripts.validate_oss`. Add `--catalog` to print the winners. "
            "The full checkout includes instructions for [rebuilding the experiments]"
            f"({GITHUB}/blob/v{version}/{name}#reproduce-the-experiments).\n\n"
            "## Run a new evaluation\n\n"
            "The [model-backed proposer and judge]"
            f"({GITHUB}/blob/v{version}/{name}#run-a-new-evaluation) require the full checkout.\n"
        )

    def link(match):
        raw = match["destination"].strip("<>")
        parts = urlsplit(raw)
        if parts.scheme or parts.netloc or not parts.path:
            return match[0]
        path = posixpath.normpath(
            posixpath.join(posixpath.dirname(source), unquote(parts.path))
        )
        suffix = raw[len(parts.path) :]
        if path == "docs/quickstart.md" and parts.fragment == "train-and-score-a-model":
            path = "README.md"
        if path in files:
            target = posixpath.relpath(path, posixpath.dirname(name) or ".")
        else:
            kind = "tree" if not posixpath.splitext(path)[1] else "blob"
            target = f"{GITHUB}/{kind}/v{version}/{path}"
        return f"[{match['label']}]({target}{suffix})"

    return LINK.sub(link, text).encode("utf-8")


def build(output, root=ROOT):
    revision, files = snapshot(root)
    version = re.search(
        rb'^version: "(\d+\.\d+\.\d+)"$', files["CITATION.cff"], re.MULTILINE
    )
    if not version:
        raise ValueError("Expected a release version in CITATION.cff")
    version = version[1].decode()
    prefix = f"Instinct-{version}"
    files["README.md"] = files.pop("docs/kit.md")
    # Isolate the scoring helpers from any installed modeling assistant.
    for package in ("modelgrove", "modelgrove/memory"):
        files[f"{package}/__init__.py"] = (
            b'"""Scoring helpers for the Instinct benchmark kit."""\n'
        )
    for name, content in files.items():
        if name.endswith(".md"):
            files[name] = document(name, content, files, version)
    files["REVISION"] = f"{revision}\n".encode()
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(files[name]).hexdigest()}  {name}\n" for name in sorted(files)
    ).encode()

    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{prefix}-benchmark.zip"
    with ZipFile(path, "x") as archive:
        for name in sorted(files):
            entry = ZipInfo(
                f"{prefix}/{name}"
            )  # Fixed DOS epoch, independent of checkout mtimes.
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(
                entry, files[name], compress_type=ZIP_DEFLATED, compresslevel=9
            )
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("dist"))
    path = build(parser.parse_args().output)
    print(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path}")


if __name__ == "__main__":
    main()
