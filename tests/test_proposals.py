"""Offline integration checks for both the original cases and the OSS edition."""

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from benchmark.proposals.oss import bench


class ResearchProposals(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.release = bench.load(bench.DATA / "release.json")
        cls.data = bench.validate(quiet=True)

    def test_archive_and_distinct_new_ids(self):
        archive = bench.ROOT.parent / "archive"
        subprocess.check_output(
            [sys.executable, str(archive / "verify.py"), "--checksums-only"]
        )
        index = bench.core.read_jsonl(archive / "original/data/cases.jsonl")
        old = {r["id"] for r in index}
        new = {r["id"] for r in self.data["cases"]}
        self.assertEqual(len(old), 72)
        self.assertGreaterEqual(len(new), 100)
        self.assertFalse(old & new)
        self.assertEqual(
            bench.catalog(self.data),
            (bench.ROOT / "catalog.md").read_text(encoding="utf-8"),
        )

    def test_new_snapshots_link_to_current_experiment_path(self):
        revision = "a" * 40
        source = bench.source(revision, "2026-12-26", "ranking", "starter")
        self.assertEqual(source["revision"], revision)
        self.assertEqual(source["url"], "../experiments/ranking.py")
        self.assertTrue((bench.DATA / source["url"]).is_file())

    def test_original_cli_can_replay_an_individual_case(self):
        archive = bench.ROOT.parent / "archive/original"
        cases = bench.core.read_jsonl(archive / "data/cases.jsonl")
        cid = cases[0]["id"]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "submissions.jsonl"
            out = Path(tmp) / "filtered.jsonl"
            reply = json.dumps(
                {"ideas": [{"change": "Encode numeric features", "rank": 1}]}
            )
            source.write_text(
                "".join(
                    json.dumps({"case_id": c["id"], "text": reply}) + "\n"
                    for c in cases[:2]
                )
            )
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "winidea",
                    "run",
                    "--model",
                    f"replay:{source}",
                    "--out",
                    str(out),
                    "--case",
                    cid,
                ],
                cwd=archive,
                capture_output=True,
                check=True,
            )
            self.assertEqual([r["case_id"] for r in bench.core.read_jsonl(out)], [cid])

    def test_rebuild_checks_optional_inputs_before_measurement(self):
        with tempfile.TemporaryDirectory() as tmp:
            command = [sys.executable, str(bench.ROOT / "build.py"), "--assets", tmp]
            rejected = subprocess.run(
                command, text=True, capture_output=True, check=False
            )
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("Missing or mismatched input", rejected.stderr)

    def test_inconsistent_bundle_rejected(self):
        for key, field, invalid in (
            ("cases", "situation", self.data["cases"][1]["situation"]),
            ("cases", "winners", ["A"]),
            ("answers", "winners", ["NONE"]),
            ("answers", "baseline_value", -1),
            ("measurements", "support", 0),
            ("measurements", "values", {"base": [1, 2], "A": [2, 3], "B": [1, 2]}),
        ):
            with self.subTest(field=field):
                rows = copy.deepcopy(self.data)
                rows[key][0][field] = invalid
                with self.assertRaises(ValueError):
                    bench.verify_rows(rows, self.release)

    def test_means_and_pairing(self):
        values = {"base": [1, 1, 1], "A": [0, 0, 0], "B": [2, 2, 2]}
        self.assertEqual(bench.summarize(values, True)[1:], ("B", 3, 3))
        self.assertEqual(bench.summarize(values, False)[1:], ("A", 3, 3))
        for bad in ([float("nan"), 2, 3], [4, 5], [0, 0, 0], [1, 1, 1]):
            with self.assertRaises(ValueError):
                bench.summarize(dict(values, B=bad), True)
        # The large outlier carries the mean but only one paired observation.
        self.assertEqual(
            bench.summarize(dict(values, B=[10, 0, 0]), True)[1:], ("B", 1, 3)
        )

    def test_blind_prompt_and_scoring(self):
        for c, a in zip(self.data["cases"], self.data["answers"]):
            prompt = bench.core.generate_prompt(c)
            self.assertIn(c["objective"], prompt)
            self.assertNotIn(a["source"]["url"], prompt)
            self.assertNotIn(bench.CANARY, prompt)
            judge = bench.core.judge_prompt(c, a, ["An example change"])
            self.assertNotIn(a["evidence"][0], judge)
            self.assertNotIn(a["source"]["url"], judge)
            self.assertNotIn(bench.CANARY, judge)
            fixtures = [g for g in self.data["judge_gold"] if g["case_id"] == c["id"]]
            for g in fixtures:
                score = bench.scoring.score(a, [g["label"]])
                self.assertEqual(score["win@1"], float(g["is_winner"]))
                self.assertEqual(score["untested"], float(g["label"] == "NONE"))

    def test_replay_cli_uses_oss_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            cid = self.data["cases"][0]["id"]
            reply = json.dumps(
                {"ideas": [{"change": "Pool recent actions", "rank": 1}]}
            )
            rows = [
                {"case_id": cid, "text": reply},
                {"case_id": "unknown-case", "text": reply},
            ]
            source = Path(tmp) / "in.jsonl"
            out = Path(tmp) / "out.jsonl"
            source.write_text("".join(json.dumps(r) + "\n" for r in rows))
            cmd = [
                sys.executable,
                str(bench.ROOT / "bench.py"),
                "run",
                "--model",
                f"replay:{source}",
                "--case",
                cid,
                "--out",
                str(out),
            ]
            for _ in range(2):
                subprocess.run(cmd, cwd=tmp, check=True, capture_output=True)
            saved = bench.core.read_jsonl(out)
            self.assertEqual([r["case_id"] for r in saved], [cid])
            self.assertEqual(saved[0]["ideas"][0]["change"], "Pool recent actions")
