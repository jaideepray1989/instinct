"""Recreate the raw reference arm from pinned manifests without executing upstream code."""
import sys
import urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(Path.cwd().parents[1]))
from modelgrove.graph import EXAMPLES, load, verify


def fetch(job):
    folder, url, path = job
    dest = folder / path
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return
    with urllib.request.urlopen(f"{url}/{path}", timeout=90) as response:
        data = response.read()
    dest.write_bytes(data)


if __name__ == "__main__":
    root = Path(".work/sources")
    for name in EXAMPLES:
        g = load(name)
        url = f"https://raw.githubusercontent.com/{g['repo']}/{g['commit']}"
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(fetch, [(root / name, url, p) for p in g["source_sha256"]]))
        print(name, verify(g, root / name), "cited files verified")
