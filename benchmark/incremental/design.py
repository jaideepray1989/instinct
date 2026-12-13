"""Matched coding sessions. The keep rule and validation winner are per task."""
from pathlib import Path
import json
import hashlib
import random

HERE = Path(__file__).resolve().parent
OUT = HERE/"results"
WORK = HERE/".work"
DOMAINS = ("instruments", "music")
FAMILIES = ("gr", "slm", "dnn")
TASKS = [f"{d}/{f}" for d in DOMAINS for f in FAMILIES]
SCREEN = (13007, 13009, 13033, 13037, 13043, 13049, 13063, 13093, 13103)
REFIT = (14009, 14011, 14029, 14033, 14051)
ARMS = ("original", "expanded")
WAVES = (1, 2)
WIDTH = 3
CHANNELS = ("title", "title_c", "desc", "desc_c", "brand", "category", "forward",
            "recent", "reverse", "same_day", "graph", "decay", "pop", "length")
def allocation():
    names = [f"L{i:02d}" for i in range(1, 2*len(SCREEN)+1)]
    random.Random(3989).shuffle(names)
    return {name: dict(pair=i//2+1, seed=SCREEN[i//2], arm=ARMS[i%2]) for i,name in enumerate(names)}

def read(p):
    return json.loads(p.read_text())

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def write(p, data):
    with p.open("x") as f:
        json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
