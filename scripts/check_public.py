"""Check committed distribution paths and, optionally, known risks in reachable history."""

import argparse
import subprocess
from pathlib import PurePosixPath

from scripts.check_docs import ROOT
from scripts.release_kit import selected_paths

RETIRED_PREFIXES = (
    "modelgrove/assets/",
    "core/assets/",
    "benchmark/proposals/archive/slm/",
    "benchmark/proposals/archive/authoring/",
    "benchmark/proposals/archive/original-rejudge/",
    "benchmark/proposals/archive/run-evidence/",
    "benchmark/proposals/archive/release-archives/",
    "benchmark/native/results/",
    "benchmark/incremental/results/",
    "benchmark/results/",
    "benchmark/patio/results/",
)


def excluded(name):
    path = PurePosixPath(name)
    return (
        name.startswith(RETIRED_PREFIXES)
        or path.suffix.lower()
        in {".gz", ".zip", ".npz", ".whl", ".pem", ".sqlite", ".db", ".pkl"}
        or any(p in {".env", ".grove", "__pycache__", "private"} for p in path.parts)
    )


def audit(root=ROOT, history=False):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root).decode().strip()

    entries = git("ls-tree", "-rz", "--full-tree", "HEAD").strip("\0").split("\0")
    tracked = set()
    for entry in entries:
        meta, name = entry.split("\t", 1)
        if not meta.startswith(("100644 blob ", "100755 blob ")):
            raise ValueError(f"Unreviewed Git object mode at {name}")
        tracked.add(name)
    unexpected = tracked - selected_paths(tracked)
    if unexpected:
        raise ValueError(f"Files outside the kit policy: {sorted(unexpected)[:8]}")
    names = tracked
    if history:
        if git("rev-parse", "--is-shallow-repository") == "true":
            raise ValueError("Use a full clone for the history check")
        # Inspect names across branches and tags, including files later deleted.
        history_paths = git(
            "log", "--all", "--format=", "-z", "--name-only", "--no-renames"
        )
        names = names.union(history_paths.split("\0"))
    blocked = sorted(n for n in names if n and excluded(n))
    if blocked:
        raise ValueError(
            f"{len(blocked)} excluded paths in scope, including {blocked[:4]}"
        )
    return len(tracked)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--history",
        action="store_true",
        help="Also inspect all local refs for retired paths",
    )
    args = parser.parse_args()
    try:
        count = audit(history=args.history)
    except ValueError as error:
        parser.error(str(error))
    print(f"Verified {count} paths at HEAD.")
    if args.history:
        print(
            "No known retired paths in local reachable history. Review hosted artifacts separately."
        )


if __name__ == "__main__":
    main()
