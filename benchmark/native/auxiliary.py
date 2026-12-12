"""Build evidence on other corpora. No access to any of the three benchmark outcomes."""
import csv
import json
import sys
import zipfile
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prepare
from modelgrove.search import Vectors

ASSET = Path(".work")
SOURCES = ("ml1m", "patio")
original_events = prepare.events


def proxy_events(domain):
    if domain == "patio":
        return original_events("Patio_Lawn_and_Garden")
    with zipfile.ZipFile(ASSET / "ml-1m.zip") as z:
        names = {x.split("::")[0]: x.split("::")[1]
                 for x in z.read("ml-1m/movies.dat").decode("latin1").splitlines()}
        records = []
        for line in z.read("ml-1m/ratings.dat").decode().splitlines():
            u, i, _, t = line.split("::")
            if int(u) <= 1600:
                records.append((u, i, int(t)))
    return records, names


if __name__ == "__main__":
    torch.set_num_threads(3)
    prepare.events = proxy_events
    prepare.DOMAINS.update({k: k for k in SOURCES})
    encoder = Vectors("../.work/encoder")
    stats = {d: prepare.prepare(d, encoder) for d in SOURCES}
    Path("results/auxiliary.json").write_text(json.dumps(stats, indent=2) + "\n")
