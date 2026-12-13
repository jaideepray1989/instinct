"""A fresh, randomized pair per validation seed. Use the existing reranking engine."""
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE/"results"
WORK = HERE/".work"
SHARED = HERE.parent/"incremental"
sys.path[:0] = [str(HERE), str(SHARED), str(HERE.parents[1])]
from benchmark.incremental.design import (DOMAINS, FAMILIES, CHANNELS, TASKS, WAVES, WIDTH,
                                          read, sha, write)

ARMS = ("no_kb", "reflect")
SCREEN = (21001,21011,21019,21023,21031,21059,21061,21067,21089)
REFIT = (22003,22013,22027,22031,22037)


def allocation():
    names = [f"R{i:02d}" for i in range(1, 19)]
    rng = random.Random(78351)
    rng.shuffle(names)
    return {name:dict(arm=ARMS[i%2], pair=i//2+1, seed=SCREEN[i//2])
            for i,name in enumerate(names)}
