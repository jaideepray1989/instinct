"""Prepare only the Patio five-core files and the pinned encoder. Keep data out of Git."""
import hashlib
import json
from pathlib import Path
import sys
from urllib.request import urlopen

import torch

PARENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PARENT))
import prepare
from modelgrove.search import REVISION, MODEL, Vectors


def fetch(target, url, fingerprint):
    if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == fingerprint:
        return
    with urlopen(url, timeout=120) as response:
        body = response.read()
    if hashlib.sha256(body).hexdigest() != fingerprint:
        raise ValueError(f"Data fingerprint mismatch for {target.name}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(body)


def main():
    torch.set_num_threads(3)
    native = PARENT/"native"
    prepare.WORK = native/".work"
    prepare.DOMAINS["patio"] = "Patio_Lawn_and_Garden"
    for line in (native/"auxiliary.sha256").read_text().splitlines():
        fingerprint, name = line.split()
        if "Patio" in name:
            url = f"https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/{name}"
            fetch(prepare.WORK/name, url, fingerprint)
    for line in (PARENT/"inputs.sha256").read_text().splitlines():
        fingerprint, name = line.split()
        if name.startswith("encoder/"):
            url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{Path(name).name}"
            fetch(PARENT/".work"/name, url, fingerprint)
    expected = json.loads((native/"results/auxiliary.json").read_text())["patio"]
    actual = prepare.prepare("patio", Vectors(str(PARENT/".work/encoder")))
    if expected != actual:
        raise ValueError("The Patio split or vectors differ from the archived pilot")


if __name__ == "__main__":
    main()
