"""Preserve original agent files and select with validation only. Earlier trial breaks ties."""
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path
import shutil

from design import HERE, OUT, TASKS, WAVES, WIDTH, WORK, allocation, read, sha, write

ARCHIVE = OUT/"validation.jsonl.gz"
LOCK = OUT/"selection.json"
PROGRAMS = HERE/"programs"


def select(rows):
    groups = defaultdict(dict)
    starters = defaultdict(set)
    assignments = allocation()
    for r in rows:
        name, cell, t = r["lab"], r["cell"], r["trial"]
        assignment = assignments[name]
        assert all(r[key] == value for key, value in assignment.items())
        assert cell in TASKS and t not in groups[name,cell]
        score = r["ndcg"]
        if score is None:
            assert r["error"] and t > 0
        else:
            assert math.isfinite(score) and 0 <= score <= 1 and not r["error"]
        if t == 0:
            starters[assignment["pair"],cell].add(score)
        groups[name,cell][t] = score
    assert len(groups) == len(TASKS)*len(assignments) and all(len(s)==1 for s in starters.values())
    result = {}
    for (name,cell), series in sorted(groups.items()):
        assert sorted(series) == list(range(7))
        result.setdefault(name,{})[cell] = [
            max((t for t in range(end+1) if series[t] is not None), key=series.get)
            for end in (3,6)]
    return result


def locked_files():
    paths = [HERE/n for n in ("PLAN.md","TASK.md","PROMPT.txt","provision.py","design.py","matrix.py",
                              "engine.py","packs.py","lock.py","refit.py")]
    paths += [OUT/n for n in ("validation.jsonl.gz","assignment.json","original.md","expanded.md",
                             "input_hashes.json","validation_inputs.json")]
    for name in allocation():
        paths.extend(PROGRAMS/name/f"wave{w}.py" for w in WAVES)
    return {str(p.relative_to(HERE)): sha(p) for p in paths}


def validate():
    lock = read(LOCK)
    if read(OUT/"assignment.json") != allocation() or locked_files() != lock["sha256"]:
        raise ValueError("Changed protocol or submission")
    with gzip.open(ARCHIVE, "rt") as f:
        if select(map(json.loads, f)) != lock["winners"]:
            raise ValueError("Selected trial differs from archived validation scores")
    return lock["winners"]


def freeze():
    rows = []
    if LOCK.exists():
        raise FileExistsError(LOCK)
    for name, info in allocation().items():
        lab = WORK/"labs"/name
        target = PROGRAMS/name
        target.mkdir(exist_ok=True,parents=True)
        assert sha(lab/"TASK.md") == sha(HERE/"TASK.md")
        assert sha(lab/"KB.md") == sha(OUT/(info["arm"]+".md"))
        shutil.copyfile(lab/"notes.md",target/"notes.md")
        base = {}
        for wave in WAVES:
            path = lab/f"wave{wave}.py"
            record = read(lab/f"scores{wave}.json")
            assert sha(path)==record["program"]
            shutil.copyfile(path,target/path.name)
            for cell in TASKS:
                observed = record["scores"][cell]
                assert [r["trial"] for r in observed] == [0,*range((wave-1)*WIDTH+1,wave*WIDTH+1)]
                if wave==1:
                    base[cell] = observed[0]["ndcg"]
                else:
                    assert observed[0]["ndcg"]==base[cell]
                    observed = observed[1:]
                rows.extend(dict(lab=name, cell=cell, **info, **r) for r in observed)
    selection = select(rows)
    with ARCHIVE.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as fp:
        for r in rows:
            fp.write((json.dumps(r, separators=(",", ":"),sort_keys=True)+"\n").encode())
    write(LOCK, dict(winners=selection,sha256=locked_files()))
    validate()
    print(len(rows), "records including starts,", sum(r["ndcg"] is None for r in rows), "failed proposals")


if __name__=="__main__":
    freeze()
