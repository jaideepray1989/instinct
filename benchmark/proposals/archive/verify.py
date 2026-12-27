"""Check the complete bundle and replay its recorded benchmark results offline."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def checked_bytes(cwd, args):
    return subprocess.check_output([sys.executable, *args], cwd=cwd, env=ENV)


def replay(cwd, expected, args):
    check(checked_bytes(cwd, args) == expected.read_bytes(), f"Replay differs: {expected.name}")
    print(f"Replayed {expected.relative_to(ROOT)}", flush=True)


def tests(suite):
    code = ROOT / suite
    checked_bytes(code, ["-m", "winidea", "validate"])
    subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-q"],
                   cwd=code, env=ENV, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checksums-only", action="store_true")
    args = parser.parse_args()
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        check(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected,
              f"Checksum mismatch: {name}")
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    for edition in manifest["release_archives"]:
        name = edition["file"]
        with ZipFile(ROOT / name) as z:
            check(z.testzip() is None, f"Corrupt release archive: {name}")
            if "extracted_copy" in edition:
                for item in z.infolist():
                    if item.is_dir():
                        continue
                    emitted = ROOT / edition["extracted_copy"] / item.filename.split("/", 1)[1]
                    check(emitted.read_bytes() == z.read(item), f"Extracted copy differs: {item.filename}")
    for name, meta in manifest["published_suites"].items():
        data = ROOT / meta["data"]
        rows = lambda f: [json.loads(l) for l in (data / f).read_text(encoding="utf-8").splitlines() if l.strip()]
        cases, answers, fixture = (rows(f) for f in ("cases.jsonl", "answers.jsonl", "judge_gold.jsonl"))
        identifiers = {x["id"] for x in cases}
        check(len(identifiers) == len(cases) == len(answers) == meta["cases"]
              and identifiers == {x["id"] for x in answers} == {x["case_id"] for x in fixture}
              and len(fixture) == meta["calibration_items"], f"Inconsistent {name} dataset")
    print("Checksums, release archives, and published dataset counts verified.", flush=True)
    if args.checksums_only:
        return
    original = ROOT / "original"
    original_command = ["-m", "winidea", "report", "results/judged.jsonl", "--versus", "Opus 5.6", "Opus 5.5"]
    replay(original, original / "results/report.md", original_command)
    replay(original, original / "results/report-after-2026-10-31.md",
           [*original_command, "--after", "2026-10-31"])
    rejudge = ROOT / "original-rejudge"
    replay(rejudge, rejudge / "analysis.txt", ["analyze.py"])
    slm = ROOT / "slm"
    for report, cmd in [
        ("pilot.md", ["winidea.slm_pilot"]),
        ("expansion/report.md", ["winidea.slm_expansion_eval", "replay"]),
        ("comparison/report.md", ["winidea.slm_compare", "replay", "--partial"]),
        ("matched-models/report.md", ["winidea.slm_matched", "replay"]),
    ]:
        replay(slm, slm / "results" / report, ["-m", *cmd])
    tests("original")
    tests("slm")


if __name__ == "__main__":
    main()
