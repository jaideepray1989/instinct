"""Exercise the public kit boundary and its offline measurement verifier."""

import hashlib
import json
import os
import shutil
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

from scripts import check_public, validate_oss
from scripts import release_kit as kit


class ReleaseKit(unittest.TestCase):
    def test_allowlist_excludes_other_assets_and_unreviewed_results(self):
        tracked = {
            folder + name
            for folder, names in kit.INCLUDE.items()
            for name in names.split()
        }
        root = kit.ROOT / "benchmark/autoresearch"
        tracked.update(p.relative_to(kit.ROOT).as_posix() for p in root.rglob("*.md"))
        tracked.update(
            p.relative_to(kit.ROOT).as_posix()
            for p in (kit.ROOT / "benchmark/proposals/cases").rglob("*.md")
        )
        tracked.update(
            p.relative_to(kit.ROOT).as_posix()
            for p in (kit.ROOT / "benchmark/heuristics/cases").rglob("*.md")
        )
        forbidden = {
            "modelgrove/assets/minilm.json.gz",
            "core/assets/minilm.json.gz",
            "benchmark/proposals/archive/run-evidence/raw.json",
            "benchmark/proposals/archive/slm/data/answers.jsonl",
            "benchmark/proposals/archive/release-archives/import.zip",
            "benchmark/autoresearch/results/pack/manifest.json",
            "benchmark/autoresearch/results/private.jsonl",
            "benchmark/tradeoffs/train.parquet",
            "benchmark/tradeoffs/gallery-test.npz",
            "benchmark/tradeoffs/results/raw.csv",
            "examples/research_memory/diagnostics/new-run.json",
            "examples/research_memory/data/unreviewed.json",
            "examples/research_memory/paired/private/pack.json",
            "examples/research_memory/paired/decisions/new-draw.json",
            "examples/research_memory/results-local/traces.json",
            "examples/researchers/results/decisions.json",
            "examples/researchers/results/expanded_ranked/raw.json",
            "examples/researchers/results/ranked_memory/raw.json",
            "results/unified/drafts.csv",
            "benchmark/native/results/users.csv",
        }
        names = kit.selected_paths(tracked | forbidden)
        self.assertFalse(names & forbidden)
        self.assertEqual(
            sum(n.startswith("benchmark/heuristics/cases/") for n in names), 56
        )
        self.assertIn("benchmark/proposals/oss/data/measurements.jsonl", names)
        self.assertIn("examples/architecture_example.py", names)
        self.assertIn("examples/researcher.py", names)
        self.assertIn("benchmark/__main__.py", names)
        self.assertIn("benchmark/autoresearch/explorer.py", names)
        self.assertIn("benchmark/autoresearch/explorer.html", names)
        self.assertIn("benchmark/autoresearch/configs/catalog.json", names)
        self.assertIn("benchmark/autoresearch/results/paired.json", names)
        self.assertIn("benchmark/autoresearch/results/paired-sample.json", names)
        self.assertIn("benchmark/autoresearch/results/paired-example-agent.json", names)
        self.assertIn("docs/agent-evaluation.md", names)
        self.assertIn("integrations/mlebench/README.md", names)
        self.assertIn("integrations/mlebench/ada-results.md", names)
        self.assertIn("integrations/mlebench/ada-results.csv", names)
        self.assertIn("integrations/mlebench/evaluate.py", names)
        for module in ("ada", "ada_other", "ada_tabular", "ada_text", "ada_vision"):
            self.assertIn(f"integrations/mlebench/{module}.py", names)
        for figure in ("experiment", "blind-transfer", "paired-gains"):
            self.assertIn(f"docs/figures/{figure}.svg", names)
        self.assertIn("benchmark/tradeoffs/results/locks.jsonl", names)
        self.assertIn("benchmark/tradeoffs/results/scores.jsonl", names)
        self.assertIn("core/memory/research.py", names)
        self.assertIn("examples/research_memory/data/cards.json", names)
        self.assertIn("examples/research_memory/diagnostics/design.sha256", names)
        self.assertIn("examples/researchers/agent.py", names)
        self.assertIn("examples/researchers/burst.py", names)
        self.assertIn("examples/researchers/grounding.py", names)
        self.assertIn("examples/researchers/planning.py", names)
        self.assertIn("examples/researchers/selection.py", names)
        self.assertIn("docs/ranked-memory.md", names)
        self.assertIn("examples/researchers/ranked_demo.py", names)
        for path in (
            "core/memory/expanded.py",
            "core/memory/mechanisms.py",
            "examples/research_memory/data/literature.json",
            "examples/research_memory/data/mechanisms.json",
            "examples/researchers/expanded_demo.py",
            "examples/researchers/expanded_ranked.py",
            "examples/researchers/results/expanded_ranked/demo.json",
            "examples/researchers/results/replication/verify.py",
        ):
            self.assertIn(path, names)
        for filename in (
            "options.csv",
            "normalized-load.json",
            "drafts.json",
            "programs.py",
            "summarize.py",
        ):
            self.assertIn(
                f"examples/researchers/results/ranked_memory/{filename}", names
            )
        for module in ("__init__", "dnn", "gr", "sets", "slm", "tabular"):
            self.assertIn(f"examples/researchers/specialists/{module}.py", names)
            self.assertIn(f"examples/researchers/ranked_blocks/{module}.py", names)
        self.assertEqual(
            sum(
                n.startswith("benchmark/autoresearch/")
                and ("/quality/" in n or "/perf/" in n)
                for n in names
            ),
            240,
        )
        with self.assertRaisesRegex(ValueError, "Missing committed files"):
            kit.selected_paths(tracked - {"LICENSE"})
        with self.assertRaisesRegex(ValueError, "task pages"):
            kit.selected_paths(
                tracked | {"benchmark/autoresearch/search/quality/dnn/unreviewed.md"}
            )

    def test_excludes_retired_paths(self):
        for path in (
            "modelgrove/assets/sample.json",
            "core/assets/sample.json",
            "benchmark/native/results/users.csv",
            "benchmark/proposals/archive/slm/data/cases.jsonl",
            "nested/input.zip",
        ):
            self.assertTrue(check_public.excluded(path))
        self.assertFalse(
            check_public.excluded(
                "benchmark/autoresearch/discovery/quality/slm/letter-case.md"
            )
        )

    @unittest.skipUnless(shutil.which("git"), "Requires Git")
    def test_kit_uses_only_committed_files_and_is_reproducible(self):
        # No dependency on the caller's Git index, hooks, branch or credentials.
        environment = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        files = {"": "CITATION.cff LICENSE README.md"}
        with (
            TemporaryDirectory() as tmp,
            patch.dict(os.environ, environment, clear=True),
            patch.dict(kit.INCLUDE, files, clear=True),
            patch.dict(kit.SUITES, clear=True),
        ):
            root = Path(tmp)

            def git(*args):
                return (
                    subprocess.check_output(
                        [
                            "git",
                            "-c",
                            "user.email=kit@example.invalid",
                            "-c",
                            "user.name=Kit Test",
                            "-c",
                            "commit.gpgsign=false",
                            "-c",
                            "core.hooksPath=.no-hooks",
                            *args,
                        ],
                        cwd=root,
                    )
                    .decode()
                    .strip()
                )

            git("init", "--quiet")
            (root / "README.md").write_text("[License](LICENSE)", encoding="utf-8")
            (root / "CITATION.cff").write_text('version: "0.5.0"\n', encoding="utf-8")
            (root / "LICENSE").write_bytes(b"approved")
            (root / "private.json").write_bytes(b"excluded")
            git("add", ".")
            git("commit", "-qm", "Create temporary kit fixture")
            commit = git("rev-parse", "HEAD")
            (root / "LICENSE").write_bytes(b"uncommitted")
            first = kit.build(root / "first", root)
            second = kit.build(root / "second", root)
            self.assertEqual(first.name, "Instinct-0.5.0-benchmark.zip")
            self.assertEqual(first.read_bytes(), second.read_bytes())
            with self.assertRaises(FileExistsError):
                kit.build(root / "first", root)
            with ZipFile(first) as archive:
                prefix = "Instinct-0.5.0/"
                self.assertTrue(
                    all(name.startswith(prefix) for name in archive.namelist())
                )
                contents = {
                    name.removeprefix(prefix): archive.read(name)
                    for name in archive.namelist()
                }
            self.assertNotIn("private.json", contents)
            self.assertEqual(contents["LICENSE"], b"approved")
            self.assertEqual(contents["REVISION"].decode().strip(), commit)
            self.assertIn(b"[License](LICENSE)", contents["README.md"])
            self.assertEqual(contents["README.md"], (root / "README.md").read_bytes())
            manifest = contents.pop("SHA256SUMS").decode()
            expected = "".join(
                f"{hashlib.sha256(contents[name]).hexdigest()}  {name}\n"
                for name in sorted(contents)
            )
            self.assertEqual(manifest, expected)


class OfflineOSS(unittest.TestCase):
    def test_recorded_cases(self):
        counts = validate_oss.validate()
        self.assertEqual(counts["cases"], 106)
        self.assertEqual(counts["interventions"], 227)
        self.assertEqual(counts["measurements"], 1493)
        self.assertEqual(counts["calibration_items"], 318)

    def test_detects_bad_effects_support_and_judge_labels(self):
        def first(name):
            rows = (
                (validate_oss.OSS / "data" / f"{name}.jsonl").read_bytes().splitlines()
            )
            return json.loads(rows[0])

        case, answer, measurement = map(first, ("cases", "answers", "measurements"))
        fixtures = [
            json.loads(r)
            for r in (validate_oss.OSS / "data/judge_gold.jsonl")
            .read_bytes()
            .splitlines()[:3]
        ]
        validate_oss.check_case(case, answer, measurement, fixtures)
        with self.assertRaisesRegex(ValueError, "support"):
            validate_oss.check_case(
                case, answer, dict(measurement, support=0), fixtures
            )
        with self.assertRaisesRegex(ValueError, "winner"):
            validate_oss.check_case(
                case, dict(answer, winners=["base"]), measurement, fixtures
            )
        with self.assertRaisesRegex(ValueError, "calibration"):
            validate_oss.check_case(case, answer, measurement, fixtures[:2])
        answer["interventions"][0]["effect"] += 1
        with self.assertRaisesRegex(ValueError, "effect"):
            validate_oss.check_case(case, answer, measurement, fixtures)
