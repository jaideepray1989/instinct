"""Package the curated benchmark and saved scorecards from committed files at HEAD."""

import argparse
import hashlib
import io
import re
import subprocess
import tarfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from scripts.check_docs import ROOT

SUITES = {
    "search": 20,
    "transfer": 50,
    "plateau": 30,
    "diagnosis": 50,
    "discovery": 50,
    "interactions": 40,
}

# Explicit paths for code and data. Generated case pages are counted separately.
INCLUDE = {
    "": """
        .gitignore CHANGELOG.md CITATION.bib CITATION.cff CONTRIBUTING.md
        LEADERBOARD.md LICENSE MANIFEST.in MEMORY.md README.md REFLECT.md SECURITY.md
        THIRD_PARTY.md pyproject.toml
    """,
    ".github/": "pull_request_template.md",
    ".github/ISSUE_TEMPLATE/": "benchmark.md bug_report.md",
    ".github/workflows/": "autoresearch.yml release.yml test.yml",
    "benchmark/": ".gitignore README.md",
    "benchmark/harness/": """
        README.md __init__.py __main__.py data.py discovery.csv evolution.py experiment.py
        google.py policy.py prepare.py ranking.py rankings.json refit.py report.py requirements.txt
    """,
    "benchmark/harness/results/": "paired.csv plan.json refits.json",
    "benchmark/harnesses/": """
        README.md __init__.py __main__.py evaluation.py experiment.py fit.py
        report.py review.py split.py splits.json suite.py workflows.py
    """,
    "benchmark/harnesses/results/": "panels.json plan.json",
    "benchmark/harnesses/oss/": """
        README.md __init__.py examples.jsonl luna.json packets.py policies.py
        scoring.py sources.py suite.py
    """,
    "benchmark/harnesses/oss/results/": "plan.json",
    "benchmark/harnesses/oss/hard/": """
        README.md __init__.py contracts.py control-low.json decoding.py helpers.py judge.py
        luna-low.json protocol.py report.py study.json suite.py tasks.py
    """,
    "benchmark/harnesses/oss/hard/results/": "plan.json",
    "benchmark/harnesses/oss/resilience/": """
        README.md __init__.py events.py luna-low.json protocol.py report.py study.json suite.py tasks.py
    """,
    "benchmark/harnesses/oss/resilience/results/": "plan.json",
    "benchmark/autoresearch/": """
        BASELINES.md DISCOVERY.md PROTOCOL.md README.md RESEARCH.md SCORING.md __init__.py
        __main__.py baselines.py challenge.py compare.py control.py diagnosis.py discovery.py
        discovery_replay.py discovery_report.py engine.py example.py experience.py
        incumbents.py interactions.py judge.py language.py participant.py plateau.py
        plateau_perception.py plateau_sequence.py plateau_structured.py recsys.py report.py
        reference.py requirements.txt research.py research_report.py resources.py scoring.py
        screening.py search.py
        spec.py structured.py study.py validate_research.py vision.py
    """,
    "benchmark/autoresearch/configs/": """
        README.md discovery.json protocol.json scoring.json suites.json
    """,
    "benchmark/autoresearch/configs/examples/": """
        plateau.slm.operator.json plateau.slm.statement.json search.dnn.ad-fields.json
        transfer.gr.cross-store.json
    """,
    "benchmark/autoresearch/diagnosis/": "README.md",
    "benchmark/autoresearch/discovery/": "README.md candidates.jsonl proposals.jsonl",
    "benchmark/autoresearch/interactions/": "README.md",
    "benchmark/autoresearch/plateau/": "README.md",
    "benchmark/autoresearch/results/": """
        diagnosis-ablations.jsonl discovery-incumbents.jsonl legacy-protocols.json
        plateau-probes.jsonl plateaus.jsonl reference-scores.jsonl references.jsonl refits.jsonl
        research-receipts.json research-refits.jsonl research-replication.jsonl
        research-search.jsonl retired-refits.jsonl retired-search.jsonl search.jsonl
    """,
    "benchmark/autoresearch/results/compression-pilot/": """
        plan.json refits.jsonl search.jsonl summary.json
    """,
    "benchmark/autoresearch/results/discovery-hard/": """
        receipts.json refits.jsonl sessions.jsonl summary.json
    """,
    "benchmark/autoresearch/search/": "README.md",
    "benchmark/autoresearch/transfer/": "README.md",
    "benchmark/combined/": """
        COMPLEMENTARY.md EVIDENCE.md EXPERIENCE.md README.md RESEARCHER.md RESULTS.md
        SELECTIVE.md UTILITY.md __init__.py analysis.py complementary.py discovery.py
        evaluate.py evidence.py experiment.py history.py inspect_case.py plan.json protocol.py
        rank.py report.py researcher.py reserve.py selective.py unified.py utility_ranking.py
    """,
    "benchmark/combined/results/": """
        pack1.jsonl pack2.jsonl receipts.json sessions.jsonl summary.json
    """,
    "benchmark/paper_memory/": """
        PAPERS.md README.md RESULTS.md __init__.py analysis.py evaluate.py experiment.py
        papers.jsonl plan.json report.py retrieval.py submit.py worker.txt
    """,
    "benchmark/paper_memory/graphs/": """
        dnn.json gr.json sets.json slm.json tabular.json temporal.json vision.json
    """,
    "benchmark/paper_memory/results/": """
        pack1.jsonl pack2.jsonl receipts.json sessions.jsonl summary.json
    """,
    "benchmark/proposals/": "README.md case_guide.json pages.py",
    "benchmark/proposals/archive/": "README.md SHA256SUMS verify.py",
    "benchmark/proposals/archive/original/": ".gitignore LICENSE README.md",
    "benchmark/proposals/archive/original/data/": "answers.jsonl cases.jsonl judge_gold.jsonl",
    "benchmark/proposals/archive/original/tests/": "test_winidea.py",
    "benchmark/proposals/archive/original/winidea/": """
        __init__.py __main__.py core.py providers.py scoring.py
    """,
    "benchmark/proposals/oss/": "README.md bench.py build.py catalog.md requirements.txt",
    "benchmark/proposals/oss/data/": """
        answers.jsonl cases.jsonl judge_gold.jsonl measurements.jsonl release.json
    """,
    "benchmark/proposals/oss/experiments/": """
        code.py ranking.py runtime.py storage.py tabular.py vision.py
    """,
    "docs/": """
        architecture-example.md assistant.md evaluation.md github-settings.md index.md
        instinct-report.pdf kit.md quickstart.md ranked-memory.md release.md requirements.txt results.md
        technical-report.md
    """,
    "docs/figures/": """
        blind-transfer.svg experiment.svg paired-gains.svg paired-refits.svg
        policy-comparison.svg proposal-f.svg ranked-film.svg ranked-memory.svg
    """,
    "docs/manual/": "home.html manual.css manual.js page.html",
    "docs/report/": "build.py",
    "examples/": "agent_memory.py architecture_example.py audit.py",
    "examples/research_memory/": "README.md diagnose.py packets.py size_control.py",
    "examples/research_memory/data/": "cards.json comparisons.json",
    "examples/research_memory/diagnostics/": """
        design.sha256 grade.json grade.sha256 grader.txt panel.sha256 protocol.md
        questions.json recall.json recall.sha256 reflect.json reflect.sha256
    """,
    "examples/researchers/": """
        AGENT.md README.md __init__.py __main__.py agent.py agent_run.py burst.py corrections.py
        grounding.py paired.csv planning.py ranked_demo.py reserve.py router.py runner.py scorecard.py selection.py variants.py
    """,
    "examples/researchers/ranked_blocks/": """
        __init__.py dnn.py gr.py sets.py slm.py tabular.py
    """,
    "examples/researchers/results/ranked_memory/": """
        drafts.json normalized-load.json options.csv programs.py summarize.py
    """,
    "examples/researchers/specialists/": """
        __init__.py dnn.py gr.py sets.py slm.py tabular.py
    """,
    "examples/researchers/policies/": """
        __init__.py ada_grid.py ada_invent.py bo_grid.py bo_invent.py
    """,
    "core/": """
        __init__.py __main__.py autoresearch.py cli.py combined.py critique.py graph.py grow.py
        harvest.py impact.py reflection.py search.py taxonomy.py tutorial.py
    """,
    "core/memory/": """
        __init__.py analysis.py cli.py complementary.py coverage.py evidence.py experience.py
        knowledge.py projection.py records.py research.py selective.py store.py
        transfer.py unified.py utility.py utility_ranker.py
    """,
    "results/": "README.md",
    "results/complementary/": "README.md discovery.csv plans.csv summary.json",
    "results/unified/": """
        README.md decisions.csv discovery.csv learning-curve.svg plans.csv summary.json
    """,
    "results/utility/": """
        README.md decisions.csv discovery.csv learning-curve.svg plans.csv pool.csv
        summary.json
    """,
    "scripts/": """
        build_manual.py bundle.py check_distribution.py check_docs.py check_public.py
        configure_github.py leaderboard.py release_kit.py render_docs.py scorecard.py
        unified_scorecard.py utility_scorecard.py validate_oss.py verify_architectures.py
    """,
    "tests/": """
        test_architecture_example.py test_attribution.py test_autoresearch.py
        test_autoresearch_agent.py test_autoresearch_baselines.py test_autoresearch_challenge.py
        test_autoresearch_combined.py test_autoresearch_complementary.py
        test_autoresearch_evidence.py test_autoresearch_experience.py
        test_autoresearch_models.py test_autoresearch_paper_memory.py
        test_autoresearch_ranked_blocks.py test_autoresearch_ranked_demo.py
        test_autoresearch_reserve.py test_autoresearch_variants.py test_autoresearch_pilot.py test_autoresearch_planning.py test_autoresearch_plateau.py test_autoresearch_quickstart.py
        test_autoresearch_research.py test_autoresearch_researcher.py
        test_autoresearch_researchers.py
        test_autoresearch_resources.py test_autoresearch_scoring.py
        test_autoresearch_selective.py test_autoresearch_suites.py test_autoresearch_unified.py
        test_autoresearch_utility_ranking.py test_complementary.py test_configure_github.py
        test_core.py test_critique.py test_docs.py test_expansion.py test_experience.py
        test_harness.py test_harness_report.py test_harnesses.py
        test_harnesses_fit.py test_harnesses_review.py test_harnesses_oss.py
        test_harnesses_decoding.py test_harnesses_hard.py test_harnesses_helpers.py
        test_harnesses_resilience.py test_harnesses_resilience_policy.py
        test_knowledge.py test_leaderboard.py test_memory.py test_memory_diagnostic.py
        test_ranked_memory_results.py test_proposals.py test_proposals_pages.py test_reflection.py test_release_kit.py
        test_render_docs.py test_research_memory.py test_scorecard.py
        test_tutorial.py test_unified_scorecard.py test_utility_scorecard.py
    """,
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
    if "benchmark/proposals/" in INCLUDE:
        page = re.compile(
            r"benchmark/proposals/cases/(?:(?:quality|perf)/(?:[a-z0-9-]+/)?)?(?:README|oss-[qp][0-9]+|[qp][0-9]+-[a-z0-9-]+)\.md"
        )
        proposals = set(filter(page.fullmatch, tracked))
        indexes = sum(p.endswith("/README.md") for p in proposals)
        if indexes != 23 or len(proposals) - indexes != 178:
            raise ValueError(
                f"Expected 178 proposal pages and 23 indexes, found {len(proposals) - indexes} and {indexes}"
            )
        files.update(proposals)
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


def build(output, root=ROOT):
    revision, files = snapshot(root)
    version = re.search(
        rb'^version: "(\d+\.\d+\.\d+)"$', files["CITATION.cff"], re.MULTILINE
    )
    if not version:
        raise ValueError("Expected a release version in CITATION.cff")
    version = version[1].decode()
    prefix = f"Instinct-{version}"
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
