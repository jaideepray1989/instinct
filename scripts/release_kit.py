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
    ".github/ISSUE_TEMPLATE/": "benchmark.md bug_report.md result.md",
    ".github/workflows/": "autoresearch.yml release.yml test.yml",
    "benchmark/": ".gitignore README.md __init__.py __main__.py",
    "benchmark/heuristics/": """
        __init__.py __main__.py baselines.py catalog.py cohorts.json encoders.py
        protocol.py report.py scoring.py session.py study.py train.py validation.py
        CASES.md PROTOCOL.md README.md
    """,
    "benchmark/heuristics/experience/": """
        __init__.py __main__.py agent.py audit.py decisions.json experiment.py
        participant.md plan.md README.md report.py reviewer.md rules.py RESULTS.md RULES.md
    """,
    "benchmark/heuristics/results/": """
        README.md astra.json panel.json participant.md plan.md replication.json
    """,
    "benchmark/tradeoffs/": """
        README.md PROTOCOL.md __init__.py __main__.py custom.py data.py delivery.py experiment.py
        groups.py metrics.py models.py news.py policy.py report.py requirements.txt retail.py suite.py
    """,
    "benchmark/tradeoffs/results/": """
        README.md audit.jsonl conflicts.csv locks.jsonl scores.jsonl tradeoffs.svg
    """,
    "benchmark/harness/": """
        README.md __init__.py __main__.py data.py discovery.csv evolution.py experiment.py
        google.py policy.py prepare.py ranking.py rankings.json refit.py report.py requirements.txt
    """,
    "benchmark/harness/results/": "paired.csv plan.json refits.json research-menus.jsonl",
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
        __main__.py baselines.py catalog.py challenge.py compare.py control.py diagnosis.py discovery.py
        discovery_replay.py discovery_report.py engine.py example.py experience.py explorer.html explorer.py factorial.py
        incumbents.py interactions.py judge.py language.py participant.py plateau.py
        plateau_perception.py plateau_sequence.py plateau_structured.py recsys.py report.py
        reference.py requirements.txt research.py research_report.py resources.py scoring.py
        results_card.py rounds.py screening.py search.py
        spec.py structured.py study.py validate_research.py vision.py
    """,
    "benchmark/autoresearch/configs/": """
        README.md catalog.json discovery.json protocol.json sample.json scoring.json suites.json
    """,
    "benchmark/autoresearch/configs/examples/": """
        plateau.slm.operator.json plateau.slm.statement.json search.dnn.ad-fields.json
        transfer.gr.cross-store.json
    """,
    "benchmark/autoresearch/diagnosis/": "README.md",
    "benchmark/autoresearch/discovery/": "README.md candidates.jsonl proposals.jsonl",
    "benchmark/autoresearch/interactions/": "README.md replication.csv",
    "benchmark/autoresearch/plateau/": "README.md",
    "benchmark/autoresearch/results/": """
        calibration-pilots.jsonl diagnosis-ablations.jsonl discovery-incumbents.jsonl legacy-protocols.json
        paired.json paired-example-agent.json paired-sample.json plateau-probes.jsonl
        plateaus.jsonl reference-scores.jsonl references.jsonl refits.jsonl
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
        agent-evaluation.md architecture-example.md assistant.md benchmark.md evaluation.md github-settings.md index.md
        instinct-report.pdf kit.md quickstart.md ranked-memory.md release.md requirements.txt results.md
        technical-report.md
    """,
    "docs/figures/": """
        blind-transfer.svg experiment.svg paired-gains.svg paired-refits.svg
        policy-comparison.svg proposal-f.svg ranked-film.svg ranked-memory.svg
    """,
    "docs/manual/": "home.html manual.css manual.js page.html",
    "docs/report/": "build.py",
    "examples/": "agent_memory.py architecture_example.py audit.py researcher.py",
    "examples/research_memory/": """
        README.md diagnose.py literature.md mechanism_diagnostics.py mechanisms.md packets.py
        size_control.py
    """,
    "examples/research_memory/data/": """
        cards.json comparisons.json literature.json mechanisms.json
    """,
    "examples/research_memory/diagnostics/": """
        design.sha256 grade.json grade.sha256 grader.txt panel.sha256 protocol.md
        questions.json recall.json recall.sha256 reflect.json reflect.sha256
    """,
    "examples/research_memory/mechanism_checks/": """
        README.md metrics.json panel.json sources.csv
    """,
    "examples/research_memory/paired/": """
        .gitignore PLAN.md PROTOCOL.md README.md adapters.py analyze.py base.py check_choices.py
        commitments.json drafts.txt execute.py finishing.txt instructions.txt novelty.py
        panels.json prepare.sh preregistered.sha256 prompts.txt reader.py recordings.py
        replay.py replay_tables.py review.txt runbook.md scope.py seal.json sources.py
        statistics49.py test_adapters.py test_statistics49.py test_timing.py timing.py
        timing_report.py timing_run.py
    """,
    "examples/research_memory/paired/decisions/": """
        altB1.json altB2.json altB3.json altC1.json altC2.json altC3.json altD1.json altD2.json
        altD3.json draft1.json draft2.json draft3.json last1.json last2.json last3.json
        recallB1.json recallB2.json recallB3.json recallC1.json recallC2.json recallC3.json
        recallD1.json recallD2.json recallD3.json reflectB1.json reflectB2.json reflectB3.json
        reflectC1.json reflectC2.json reflectC3.json reflectD1.json reflectD2.json
        reflectD3.json vote102bb50abc.json vote26207dc8b1.json vote3091d3c32b.json
        vote7265f04cbd.json vote8b43c92c66.json vote922fe2bfbf.json voteda4d50a477.json
        votedd6a20d2b2.json votef3cc81ec7b.json
    """,
    "examples/research_memory/paired/delayed/": """
        .gitignore PLAN.md README.md bindings.json locks.json packs.json paired.csv
        protocol.sha256 rates.csv refits.json review.csv review.txt tests.csv
    """,
    "examples/research_memory/paired/delayed/votes/": "1.json 2.json 3.json",
    "examples/research_memory/paired/kb/": "audit.json coverage.csv roster.csv",
    "examples/research_memory/paired/kb/combined/": "cards.json comparisons.json",
    "examples/research_memory/paired/kb/papers/": "cards.json comparisons.json",
    "examples/research_memory/paired/public/": "tasks.json",
    "examples/research_memory/paired/public/code/": """
        I01.json I02.json I03.json I04.json I05.json I06.json I07.json I08.json I09.json
        I10.json I11.json I12.json I13.json I14.json I15.json I16.json I17.json I18.json
        I19.json I20.json I21.json I22.json I23.json I24.json I25.json I26.json I27.json
        I28.json
    """,
    "examples/research_memory/paired/public/start/": """
        I01.json I02.json I03.json I04.json I05.json I06.json I07.json I08.json I09.json
        I10.json I11.json I12.json I13.json I14.json I15.json I16.json I17.json I18.json
        I19.json I20.json I21.json I22.json I23.json I24.json I25.json I26.json I27.json
        I28.json P01.json P02.json P03.json P04.json P05.json P06.json P07.json P08.json
        P09.json P10.json P11.json P12.json P13.json P14.json P15.json P16.json P17.json
        P18.json P19.json P20.json P21.json
    """,
    "examples/research_memory/paired/recordings/": "refits.jsonl validation.jsonl",
    "examples/research_memory/paired/tables/": """
        accounting.json leave_one_source_out.csv novelty.csv operations.csv paired.csv rates.csv
        sessions.csv subgroups.csv tests.csv
    """,
    "examples/researchers/": """
        AGENT.md README.md __init__.py __main__.py agent.py agent_run.py burst.py corrections.py
        diagnosis_audit.py diagnosis-calibration.csv diagnosis-evidence.csv
        expanded_demo.py expanded_ranked.py grounding.py mechanism_memory.py paired.csv
        paired_design.py planning.py ranked_demo.py reserve.py router.py runner.py scorecard.py
        selection.py template_memory.py variants.py
    """,
    "examples/researchers/calibrated_blocks/": "__init__.py dnn.py gr.py sets.py",
    "examples/researchers/early_blocks/": "__init__.py dnn.py gr.py",
    "examples/researchers/evidence_blocks/": """
        __init__.py agreement.py audit.py authored.py calibration.py catalogue.py complement.py
        composition.py contrast.py diversity.py dnn.py events.py fallback.py gr.py matched.py
        pins.py readout.py routing.py slate.py
    """,
    "examples/researchers/policies/": """
        __init__.py ada_grid.py ada_invent.py bo_grid.py bo_invent.py
    """,
    "examples/researchers/rank_layers/": "__init__.py dnn.py gr.py",
    "examples/researchers/ranked_blocks/": """
        __init__.py dnn.py gr.py sets.py slm.py tabular.py
    """,
    "examples/researchers/results/agreement/": """
        PLAN.md README.md draws.csv groups.csv menus.csv omit.csv options.csv pairs.csv
        profiles.csv tasks.csv verify.py
    """,
    "examples/researchers/results/authored_ranked/": """
        PLAN.md README.md attempts.csv backup.csv decisions.csv draws.csv families.csv flow.csv
        paired.csv tasks.csv verify.py
    """,
    "examples/researchers/results/calibrated_memory/": """
        README.md controls.csv families.csv paired.csv tasks.csv tests.csv
    """,
    "examples/researchers/results/catalogue_ranked/": """
        PLAN.md README.md decisions.csv draws.csv experiments.csv families.csv paired.csv
        panels.csv primary.csv probes.csv sensitivity.csv sizes.csv tasks.csv validation.csv
        verify.py
    """,
    "examples/researchers/results/complement/": """
        PLAN.md README.md choices.csv groups.csv omit.csv pairs.csv profiles.csv runs.csv
        tasks.csv verify.py
    """,
    "examples/researchers/results/composed_ranked/": """
        PLAN.md README.md attempts.csv decisions.csv draws.csv families.csv flow.csv paired.csv
        tasks.csv verify.py
    """,
    "examples/researchers/results/contrast_ranked/": """
        PLAN.md README.md attempts.csv backup.csv decisions.csv draws.csv evidence.csv
        families.csv flow.csv omit.csv paired.csv tasks.csv verify.py
    """,
    "examples/researchers/results/early_ranked/": """
        PLAN.md README.md decisions.csv draws.csv experiments.csv families.csv freeze.sha256
        implementation.sha256 initial.csv paired.csv panels.csv primary.csv protocol.sha256
        receipts.csv repeats.csv scoring.sha256 selection.csv sensitivity.csv summarize.py
        tasks.csv
    """,
    "examples/researchers/results/evidence_blocks/": "README.md admission.csv probes.csv",
    "examples/researchers/results/expanded_memory/": """
        README.md controls.csv draws.csv families.csv paired.csv routing.csv sensitivity.csv
        sources.csv summarize.py tasks.csv tests.csv validation.csv
    """,
    "examples/researchers/results/expanded_ranked/": """
        README.md comparisons.csv decisions.csv demo.json draws.csv experiments.csv families.csv
        funnel.csv paired.csv sensitivity.csv summarize.py tasks.csv tests.csv
    """,
    "examples/researchers/results/matched_library/": """
        PLAN.md README.md __init__.py choices.csv groups.csv omit.csv pairs.csv runs.csv
        tasks.csv verify.py
    """,
    "examples/researchers/results/mechanism_memory/": """
        README.md controls.csv diversity.csv draws.csv experiments.csv families.csv
        mechanisms.csv paired.csv sensitivity.csv summarize.py tasks.csv tests.csv
        validation.csv
    """,
    "examples/researchers/results/operator_transfer/": """
        CORRECTION.md FOLLOWUP.md PLAN.md README.md draws.csv experiments.csv fallback-check.csv
        fallback.csv fallback_results.py families.csv interface.txt mechanisms.csv paired.csv
        panels.csv primary.csv replay_fallback.py rescue.csv routes.csv selection.csv
        summarize.py tasks.csv
    """,
    "examples/researchers/results/rank_layers/": """
        OPPORTUNITY.md PLAN.md README.md comparisons.csv histories.csv opportunity.py
        options.csv summary.csv tasks.csv verify.py
    """,
    "examples/researchers/results/ranked_memory/": """
        drafts.json normalized-load.json options.csv programs.py summarize.py
    """,
    "examples/researchers/results/ranking_audit/": """
        PLAN.md README.md coverage.csv means.csv options.csv paired.csv reviews.csv tasks.csv
        verify.py
    """,
    "examples/researchers/results/readout/": """
        PLAN.md README.md approved-direct.json census.csv choices.csv groups.csv omit.csv
        pairs.csv profiles.csv runs.csv signals.csv tasks.csv verify.py
    """,
    "examples/researchers/results/replication/": """
        PLAN.md README.md decisions.csv edits.csv measurements.json pairs.csv summary.json
        tasks.csv verify.py
    """,
    "examples/researchers/results/routing/": """
        PLAN.md README.md __init__.py components.py gates.csv groups.csv omit.csv outcomes.csv
        pairs.csv tasks.csv verify.py
    """,
    "examples/researchers/results/signal_ranked/": """
        PLAN.md README.md decisions.csv draws.csv experiments.csv families.csv freeze.sha256
        funnel.csv implementation.sha256 paired.csv panels.csv primary.csv protocol.sha256
        sensitivity.csv summarize.py tasks.csv
    """,
    "examples/researchers/results/template_memory/": """
        README.md controls.csv diversity.csv draws.csv experiments.csv families.csv funnel.csv
        mechanisms.csv menus.csv paired.csv sensitivity.csv summarize.py tasks.csv tests.csv
        validation.csv
    """,
    "examples/researchers/results/transfer_ranked/": """
        README.md controls.csv draws.csv families.csv mechanisms.csv paired.csv quality.csv
        summarize.py tasks.csv tests.csv validation.csv
    """,
    "examples/researchers/signal_blocks/": "__init__.py dnn.py gr.py",
    "examples/researchers/specialists/": """
        __init__.py dnn.py gr.py sets.py slm.py tabular.py
    """,
    "examples/researchers/transfer_blocks/": "__init__.py dnn.py gr.py selection.py",
    "core/": """
        __init__.py __main__.py autoresearch.py cli.py combined.py critique.py graph.py grow.py
        harvest.py impact.py reflection.py search.py taxonomy.py tutorial.py
    """,
    "core/memory/": """
        __init__.py analysis.py cli.py complementary.py coverage.py evidence.py expanded.py
        experience.py knowledge.py mechanisms.py projection.py records.py research.py
        selective.py store.py transfer.py unified.py utility.py utility_ranker.py
    """,
    "integrations/mlebench/": """
        README.md ada-results.md ada-results.csv evaluate.py ada.py ada_other.py ada_tabular.py ada_text.py ada_vision.py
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
        test_agreement_results.py test_architecture_example.py test_attribution.py
        test_authored.py test_authored_results.py test_autoresearch.py
        test_autoresearch_agent.py test_autoresearch_baselines.py
        test_autoresearch_calibrated_blocks.py test_autoresearch_challenge.py
        test_autoresearch_combined.py test_autoresearch_complementary.py
        test_autoresearch_cross_init.py test_autoresearch_early_blocks.py
        test_autoresearch_evidence.py test_autoresearch_evidence_blocks.py
        test_autoresearch_expanded.py test_autoresearch_experience.py
        test_autoresearch_models.py test_autoresearch_paired.py test_autoresearch_paper_memory.py test_autoresearch_pilot.py
        test_autoresearch_planning.py test_autoresearch_plateau.py
        test_autoresearch_quickstart.py test_autoresearch_ranked_blocks.py
        test_autoresearch_ranked_demo.py test_autoresearch_research.py
        test_autoresearch_researcher.py test_autoresearch_researchers.py
        test_autoresearch_reserve.py test_autoresearch_resources.py test_autoresearch_scoring.py
        test_autoresearch_selective.py test_autoresearch_signal_blocks.py
        test_autoresearch_suites.py test_autoresearch_transfer.py test_autoresearch_unified.py
        test_autoresearch_utility_ranking.py test_autoresearch_variants.py
        test_catalogue_mixture.py test_catalogue_results.py test_complement_agent.py
        test_complement_proxy.py test_complement_results.py test_complementary.py
        test_composed_results.py test_configure_github.py test_contrast.py
        test_contrast_results.py test_core.py test_critique.py test_docs.py
        test_early_results.py test_event_catalogue.py test_expanded_ranked.py test_expansion.py
        test_experience.py test_harness.py test_harness_report.py test_harnesses.py
        test_harnesses_decoding.py test_harnesses_fit.py test_harnesses_hard.py
        test_harnesses_helpers.py test_harnesses_oss.py test_harnesses_resilience.py
        test_harnesses_resilience_policy.py test_harnesses_review.py test_knowledge.py test_heuristics.py
        test_heuristic_memory.py
        test_leaderboard.py test_matched_library_results.py test_matched_researcher.py
        test_mechanisms.py test_memory.py test_memory_diagnostic.py test_mlebench_lite.py test_operator_transfer.py
        test_paired_design.py test_proposals.py test_proposals_pages.py test_rank_calibration.py
        test_rank_layers.py test_rank_layers_dnn.py test_rank_layers_gr.py
        test_rank_layers_results.py test_ranked_memory_results.py test_ranked_replication.py
        test_ranking_audit.py test_readout_proxy.py test_readout_results.py test_reflection.py
        test_release_kit.py test_render_docs.py test_research_diversity.py
        test_research_literature.py test_research_memory.py test_routed_architecture.py
        test_routing_components.py test_routing_results.py test_scorecard.py
        test_signal_results.py test_slate_operators.py test_template_memory.py
        test_tradeoffs.py test_training_agreement.py test_tutorial.py test_unified_scorecard.py
        test_utility_scorecard.py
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
    if "benchmark/heuristics/" in INCLUDE:
        page = re.compile(
            r"benchmark/heuristics/cases/(dnn|gr|sets|slm|tabular|temporal|vision)/[a-z]+-[a-f0-9]{8}\.md"
        )
        targets = set(filter(page.fullmatch, tracked))
        if len(targets) != 56:
            raise ValueError(f"Expected 56 heuristic task pages, found {len(targets)}")
        files.update(targets)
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
