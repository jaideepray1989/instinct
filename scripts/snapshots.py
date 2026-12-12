"""Download pinned Python-only snapshots for verification. Never execute upstream code."""
import re
import sys
import tarfile
import urllib.request
from pathlib import Path, PurePosixPath

from modelgrove.graph import ADDITIONS, load, verify


def download(name, root):
    graph = load(name)
    repo, sha = graph["repo"], graph["commit"]
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo) or not re.fullmatch("[a-f0-9]{40}", sha):
        raise ValueError("Expected a pinned GitHub revision")
    folder = root / name
    folder.mkdir(parents=True, exist_ok=False)
    url = f"https://codeload.github.com/{repo}/tar.gz/{sha}"
    with urllib.request.urlopen(url, timeout=90) as response, tarfile.open(fileobj=response, mode="r|gz") as tar:
        for member in tar:
            path = PurePosixPath(member.name)
            if not member.isfile() or path.suffix != ".py":
                continue
            if (path.is_absolute() or ".." in path.parts or len(path.parts) < 2
                    or "\\" in member.name or ":" in member.name):
                raise ValueError("Invalid snapshot member")
            dest = folder.joinpath(*path.parts[1:])
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as out:
                out.write(tar.extractfile(member).read())
    print(name, verify(graph, folder), "cited files matched")


if __name__ == "__main__":
    for corpus in ADDITIONS:
        download(corpus, Path(sys.argv[1]))
