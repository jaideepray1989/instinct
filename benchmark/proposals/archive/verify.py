"""Validate the 72 licensed WinningIdeaBench cases and run the local CLI tests."""

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT / "original"
NAMES = ("cases", "answers", "judge_gold")


def verify():
    manifest = (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    expected = {
        name: digest for digest, name in (line.split("  ", 1) for line in manifest)
    }
    files = [f"original/data/{stem}.jsonl" for stem in NAMES]
    if len(manifest) != len(files) or set(expected) != set(files):
        raise ValueError("Expected one checksum per input file")
    data = []
    for name in files:
        blob = (ROOT / name).read_bytes()
        if hashlib.sha256(blob).hexdigest() != expected[name]:
            raise ValueError(f"Checksum mismatch in {name}")
        data.append([json.loads(line) for line in blob.splitlines() if line.strip()])
    cases, answers, fixtures = data
    ids = [r["id"] for r in cases]
    if (
        len(set(ids)) != 72
        or len(ids) != 72
        or set(ids) != {r["id"] for r in answers}
        or len(answers) != 72
        or Counter(r["case_id"] for r in fixtures) != Counter({cid: 3 for cid in ids})
    ):
        raise ValueError("Inconsistent prompt, key or calibration set")
    print(
        "Verified 72 original prompts, 72 keys and 216 calibration items.", flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checksums-only", action="store_true", help="Skip CLI tests")
    args = parser.parse_args()
    verify()
    if not args.checksums_only:
        for command in (
            ["winidea", "validate"],
            ["unittest", "discover", "-s", "tests", "-q"],
        ):
            subprocess.run(
                [sys.executable, "-B", "-m", *command], cwd=ORIGINAL, check=True
            )
