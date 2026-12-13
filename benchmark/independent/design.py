"""Two continuations per independent search. Shuffle the agent IDs within the trial."""
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE/"results"
WORK = HERE/".work"
SHARED = HERE.parent/"incremental"
PREVIOUS = HERE.parent/"agent_reflect"
sys.path[:0] = [str(HERE), str(SHARED), str(HERE.parents[1])]
from benchmark.incremental.design import (DOMAINS, FAMILIES, CHANNELS, TASKS, WAVES, WIDTH,
                                          read, sha, write)

ARMS = ("no_kb", "reflect")
SCREEN = (31001,31011,31019,31023,31031,31059,31061,31067,31089)
REFIT = (32003,32013,32027,32031,32037)


def starts():
    return {f"B{i:02d}":dict(pair=i,seed=s) for i,s in enumerate(SCREEN,1)}


def allocation():
    names = [f"A{i:02d}" for i in range(1,2*len(SCREEN)+1)]
    random.Random(61213).shuffle(names)
    return {name:dict(arm=ARMS[i%2], pair=i//2+1, seed=SCREEN[i//2])
            for i,name in enumerate(names)}
